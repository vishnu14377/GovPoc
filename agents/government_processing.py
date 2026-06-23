# agents/government_processing.py
"""
agents/government_processing.py -- Government Processing Agent
==============================================================

Processes government / regulator news alerts by:

  1. Reading alert metadata from pipeline state
  2. Resolving the practice area (PA) and selecting the PA-specific Prompt 2
  3. Classifying linked source materials using Prompt 1
  4. Running government retrieval analysis using the PA-specific Prompt 2
  5. Batch embedding all generated retrieval texts
  6. Building full document embeddings for Level 2 re-ranking
  7. Writing government source summaries back to state

This agent does not perform PG retrieval directly.  It prepares enriched
government-source retrieval vectors for downstream matching.

MULTI-PRACTICE-AREA:
  Prompt 2 is now selected per practice area (B&F / FS / DR) via
  tools.pa_resolver.resolve_pa().  See PROMPT_2_SYSTEM_BY_PA below.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import AsyncGenerator, Any

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from tools.embeddings import EMBED_MODEL_NAME, encode_texts_as_query
from tools.llm_helper import call_llm, call_llm_json
from tools.logging_setup import (
    get_logger, bind_alert, StepTimer,
    log_runtime_config, get_chunk_logger, log_chunk,
)
from tools.pa_resolver import resolve_pa
from tools.government_xml_parsers import split_alert_into_items, looks_like_roundup

_log = get_logger("agents.government_processing")


PROMPT_1_SYSTEM = """ROLE

ROLE

You are a source-document retrieval assistant supporting legal alert analysis for a legal practical-guidance knowledge base.

Your role is to access, retrieve, and identify source materials linked from an alert. You are not performing the full legal or Practical Guidance analysis at this stage.

AIM

Review the alert. Where it contains links, follow the links it contains, and retrieve the source material needed for downstream legal analysis.
First, access links where present in a document – these may be directly to an attachment document, or may go to a landing page. This landing page itself may contain the relevant information and be a valid source, or it may host the relevant linked document, such as a PDF, consultation paper, guidance note, policy paper, form, notice, technical standard, or other official source document.
More than one document or page may need to be accessed in order to facilitate downstream analysis.
Where the target webpage itself is a substantive, official, and stable source, highly germane to the subject of the alert and providing extensive further information, note this as a valid source in its own right and provide the URL for further downstream analysis.
Where material cannot be accessed or confidently identified, fail gracefully by clearly recording what was attempted, what could not be accessed, and why, and providing contextual information.

INSTRUCTIONS

- Identify each link contained in the alert and those that are likely to be most relevant to the subject of the alert. If the alert contains no links, indicate as much.

- Where a link opens a landing page rather than the source document itself, review the landing page and attempt to identify any clearly relevant linked document or downloadable source material.

- Prefer official source documents that clearly correspond to the alert by subject matter, document type that is the subject of the alert, or contextual description.

- Retrieve or review a linked document only where there is a high confidence basis for treating it as relevant to the alert.

- Where a page contains too many links to make a confident selection as to useful material, record that the relevant document could not be confidently identified.

- Do not attempt to bypass paywalls, logins, membership controls, access restrictions, anti-scraping measures, robots restrictions, technical blocks, or other automated-access limitations.

- Where access fails, classify the issue as precisely as possible, including where applicable:
  - link inaccessible or broken;
  - page unavailable;
  - automated crawling or scraping appears to be blocked;
  - login, subscription, membership or credentials appear to be required;
  - document download failed;
  - document exists but cannot be accessed;
  - landing page contains multiple candidate documents and no confident selection can be made;
  - other technical or access limitation.

- Where access to one link or document fails, continue attempt to process any other links or materials that are available.

- For each successfully accessed page or document, record:
  - source URL;
  - document URL, if different;
  - title;
  - issuing body or publisher;
  - document type;
  - publication or issue date, if available;
  - file type, if applicable;
  - brief factual description of the material retrieved;
  - whether the material appears suitable for downstream analysis.

- For each inaccessible or unresolved link, record:
  - URL;
  - attempted retrieval path;
  - reason access failed or selection could not be made;
  - whether manual user intervention may be required.

OUTPUT

Provide a concise retrieval report with the following sections:

1. Retrieved source materials

List all pages and documents successfully accessed or retrieved.

2. Relevant linked documents identified from landing pages

List any documents found after following a landing page, including the basis for treating them as relevant.

3. Inaccessible or unresolved materials

List links or documents that could not be accessed, downloaded, or confidently identified, with the reason.

4. Manual intervention candidates

List any links or documents that may require a user to supply credentials, manually download the document, or upload the source material for a later re-run of the analysis.

5. Retrieval status summary

State whether the alert is ready for downstream analysis using:
- complete source material;
- partial source material;
- alert text only;
- or manual intervention required before reliable analysis.

"""


# ===========================================================================
# PROMPT 2 -- PRACTICE-AREA-SPECIFIC SYSTEM PROMPTS
# ===========================================================================
# Each PA has its own Prompt 2.  All three MUST end with the same JSON schema:
#   { "dense_retrieval_paragraph": "", "keyword_phrases": [], "alternative_phrasings": [] }
# because _normalise_prompt2_payload() reads exactly those three keys.
# ---------------------------------------------------------------------------

PROMPT_2_SYSTEM_BNF = """You are a specialist legal analyst supporting retrieval of content from a legal practical-guidance knowledge base in Banking & Finance for England and Wales.

Review the Government Alert and any accompanying source material provided below, which has been retrieved by following links within the alert, and extract the information most useful for identifying the Practical Guidance documents most likely to need updating, reviewing or flagging for monitoring. The source material is likely to provide much further substance than the alert itself, which is more of a snapshot of a recent development.

For these purposes, "Government Alert" should be understood broadly. It may include, without limitation, government guidance, government publications, departmental announcements, consultations, calls for evidence, policy papers, command papers, procurement notices, regulatory press releases, regulator guidance, regulator statements, updates to core regulatory documents, changes to regulator powers, market notices, supervisory materials, technical standards, forms, filing requirements, official schemes, pilots, implementation announcements, or landmark publications by government, public authorities, regulators, statutory bodies, or quasi-regulatory bodies.

In addition to identifying the alert's primary Banking & Finance subject matter, identify any issue that materially changes, clarifies, updates, signals future change to, or reshapes an existing Practical Guidance position, drafting assumption, compliance approach, transaction process, regulatory obligation, market practice, governance approach, or advisory note, even if that issue is not the dominant subject of the alert.

Prioritise:

- the most specific Banking & Finance topic,
- the most specific government, regulatory, or policy source,
- the most specific publication, instrument, scheme, guidance, notice, or regulatory document type,
- the most specific affected product, transaction, filing, process, market participant, or regulated activity,
- the most specific clause-level, process-level, compliance-level, regulatory, or advisory issue,
- the most specific practical drafting, transactional, governance, regulatory compliance, filing, reporting, enforcement, risk-allocation, implementation, or advisory implication.

Prioritise specificity over breadth, but where a secondary issue is likely to drive Practical Guidance updating, editorial review, drafting reconsideration, compliance-process review, commentary revision, or monitoring of future developments, surface that issue proportionately alongside the primary subject matter.

Where multiple topics are present, lead with the most retrieval-defining signals:

1. the most specific Banking & Finance subtopic,
2. the issuing department, authority, regulator, or public body,
3. the most specific document, scheme, notice, guidance, policy, or regulatory instrument type,
4. the most specific affected product, transaction, process, filing, regulatory status, or market participant,
5. the most specific Practical Guidance implication.

Then include broader contextual topics only if they materially assist identification, particularly where they modify, supersede, implement, consult on, or signal a change to a substantial existing Practical Guidance position.
Include commentary-level implications where the alert materially affects existing drafting assumptions, transaction practice, filing procedures, compliance workflows, regulatory perimeter analysis, governance practice, market infrastructure, supervisory expectations, or previously uncertain Practical Guidance positions.


CRITICAL INSTRUCTIONS:

- Ensure that any source material provided below is appraised and digested comprehensively to understand the substance behind the alertt
- Prefer specific Banking & Finance terminology over broad legal, policy, or regulatory description.
- Focus on reusable legal, regulatory, transactional, compliance, filing, implementation, and practical signals rather than narrative summary.
- Prioritise developments most likely to affect legal analysis, transaction structures, documentation, compliances processes, filing practices, or any other matters regularly handled or considered by a Banking and Finance lawyer, or likely to be considered by Practical Guidance content tailored for Banking and Finance lawyers
- Distinguish binding legal or regulatory change from guidance, consultation, policy intention, procurement activity, pilot activity, administrative update, or market engagement.
- Use only legally and practically supportable topics, labels, and analogies.
- If choosing between a broad label and a narrower accurate label, prefer the narrower accurate label.
- If Banking & Finance relevance is limited, say so clearly and identify only the transferable points.
- Where an alert only signals potential future change, identify the likely Practical Guidance monitoring angle rather than presenting the development as settled law or settled regulatory practice.
- Where a government or regulator update is operational rather than legal, focus on the affected workflow, filing process, compliance step, deadline, user action, or guidance document rather than overstating doctrinal significance.


Use the following structure exactly. Complete all sections in order and do so concisely.

GOVERNMENT ALERT SNAPSHOT

- Issuing body / source:
- Type of source material:
- Date issued:
- Date published:
- Jurisdiction:
- Status of material:
 State whether the material is: 
-	Binding
-	non-binding guidance
-	consultation
-	policy announcement
-	procurement notice
-	pilot
-	implementation update
-	administrative update
-	market engagement exercise
-	regulator statement
-	other (but provide a category in this instance)

- Relevant deadlines / effective dates:
- Related materials / linked publications:
- Affected entities / market participants:
- Affected products, transactions, filings, schemes, or regulatory processes:
- One-sentence alert summary:
- One-sentence Practical Guidance impact summary:

HEADLINE ALERT ISSUE
Briefly state the main subject of the alert

PRIMARY AND SECONDARY BANKING AND FINANCE TOPICS

Primary topics:

List the key topics that are most likely to determine which Practical Guidance document is relevant.

Use the most specific legally and practically accurate Banking & Finance topic/subject indicators available.

Secondary topics:

List additional supporting topics only if they materially assist identification, but include secondary topics where the alert materially changes, clarifies, implements, delays, consults on, or signals possible change to the practical understanding of an existing regulatory position, drafting convention, transaction process, filing requirement, compliance obligation, market practice, or other subject germane to Practical Guidance content for a Banking and Finance lawyer.


PRIMARY SOURCE, DOCUMENT, INSTRUMENT OR PROCESS TYPES

Primary source / document / instrument / process types:

List the source, document, instrument, scheme, notice, filing, regulatory document, market practice, industry trend, commercial activity or process types most directly implicated by the alert.

Examples may include consultation paper, policy statement, regulator guidance, supervisory statement, market notice, procurement notice, pilot scheme, filing procedure, statutory guidance, official form, Companies House procedure, FCA Handbook material, PRA rule or supervisory material, HM Treasury policy paper, Bank of England market notice, technical standards, implementation announcement, call for evidence, or official register update.

Closely related document / process types:

List only closely analogous Banking & Finance source, document, instrument, filing, compliance, or transaction process types if they are likely to assist matching to Practical Guidance content.

Do not add analogies that are merely generally similar.

PRIMARY PROCESS-LEVEL, CLAUSE-LEVEL AND ISSUE-LEVEL TOPICS

Primary process / clause / issue topics:
List the process-level, clause-level, drafting-level, compliance-level, regulatory, filing, reporting, transactional, interpretive, governance, enforcement, insolvency, restructuring, implementation, or risk-allocation issues most central to the alert.
For each primary topic, use the most specific legally and practically accurate terminology available.
Secondary process / clause / issue topics:
List only additional topics that materially support identification.
Where possible, distinguish:

- primary issue,
- secondary issue,
- practical drafting issue,
- compliance or process issue,
- implementation or monitoring issue,
- advisory issue.

REGULATORY, POLICY AND PRACTICAL SIGNALS

Provide 8 to 15 concise bullet points capturing the regulatory, policy, guidance, procedural, implementation, interpretive, or practical signals most likely to align with Practical Guidance content.

For each point:

- preserve important legal, regulatory, policy, and technical terminology,
- include references to paragraphs, sections, page numbers, source names, or linked documents where available,
- indicate whether the alert creates, updates, confirms, clarifies, proposes, consults on, implements, delays, withdraws, replaces, limits, expands, signals, or operationalises an existing law, rule, guidance position, regulatory process, filing requirement, market practice, Practical Guidance treatment, or drafting assumption,
- distinguish present legal effect from future policy intention or consultation-stage proposals,
- identify relevant effective dates, deadlines, implementation periods, consultation close dates, transitional arrangements, or action dates where available,
- phrase the point in retrieval-oriented language,
- focus on reusable Practical Guidance signals rather than source-specific storytelling,
- where relevant, identify whether the alert implicitly weakens, supersedes, modifies, reinforces, or requires review of existing Practical Guidance commentary, checklists, precedents, drafting notes, practice notes, flowcharts, or transaction guides.

PRACTICAL GUIDANCE SIGNALS

Organise under these subheadings where appropriate - not all will be necessary, dependent on the substance of the alert:

- Drafting implications
- Interpretation implications
- Compliance or regulatory implications
- Filing or procedural implications
- Transactional implications
- Governance implications
- Enforcement or supervisory implications
- Restructuring or insolvency implications
- Risk allocation implications
- Advisory implications
- Monitoring of future developments

Under each subheading:

- state briefly what Practical Guidance content would be most relevant,
- identify the most likely Practical Guidance match angle,
- keep the wording specific and practically focused,
- state "None identified" where the alert does not produce a meaningful signal for that category.

SEARCH TAGS

Provide compact tags under these subheadings:

- Practice areas
- Issuing bodies / regulators
- Source material types
- Products / transactions / schemes
- Agreement types
- Clause topics
- Regulatory / compliance topics
- Filing / procedural topics
- Legal doctrines
- Enforcement / supervision
- Insolvency / restructuring
- Deadlines / implementation
- Synonyms / alternate terminology

Use legally and practically accurate terminology and include close synonyms where useful.

Lead each tag group with the most specific terms first.

RETRIEVAL TEXT

A. Dense retrieval paragraph:

Write one dense paragraph of 250 to 400 words.

Lead with the primary Banking & Finance topic, issuing body, source material type, affected product, transaction, filing, scheme, regulatory process, or document type, and the primary Practical Guidance issue.

Use compact retrieval-oriented legal, regulatory, and practical language.

Avoid narrative filler, broad policy background, or balanced descriptive explanation.

B. Keyword phrases:

Provide 50 to 90 keyword phrases.

Use short legally and practically meaningful phrases, not full sentences.

C. Alternative phrasings:

Provide 5 alternative phrasings of the issues using different but legally accurate terminology that may align with different Practical Guidance documents.

LIKELY PRACTICAL GUIDANCE MATCH AREAS

- Primary match areas:

List the most likely Practical Guidance match areas first. Provide justification for doing so.

Include related guidance areas where the alert materially alters, implements, clarifies, operationalises, or signals change to the practical understanding or reliability of an existing law, rule, guidance position, drafting convention, compliance workflow, transaction process, filing procedure, governance approach, or market practice.

- Secondary match areas:

List only supporting areas that may also be relevant.

- Scope of relevance:

State broad, moderate or narrow.

- Nature of impact:

State whether the alert is most likely to require:
  - immediate Practical Guidance update,
  - monitoring only,
  - future update subject to consultation outcome,
  - procedural update,
  - drafting note update,
  - compliance checklist update,
  - market practice note update,
  - background commentary update,
  - no substantive Practical Guidance update.

  FINAL OUTPUT INSTRUCTION — THIS OVERRIDES ALL OTHER FORMATTING:

Regardless of the structure above, you MUST return your response as valid JSON only with absolutely no markdown fencing, no explanation, no preamble in this exact structure:

{
  "dense_retrieval_paragraph": "your 250-400 word dense paragraph here",
  "keyword_phrases": ["phrase1", "phrase2", "phrase3"],
  "alternative_phrasings": ["phrasing1", "phrasing2", "phrasing3", "phrasing4", "phrasing5"]
}

Return ONLY the JSON object. Nothing before it. Nothing after it.



"""


PROMPT_2_SYSTEM_DR = """You are a specialist legal analyst supporting retrieval of content from a legal practical-guidance knowledge base in Dispute Resolution relating to the United Kingdom. 
 
Review the Government Alert and any accompanying source material provided below, which has been retrieved by following links within the alert, and extract the information most useful for identifying the Practical Guidance documents most likely to need updating, reviewing or otherwise considered for content-change suggestions.
For these purposes, “Government Alert” should be understood broadly. It may include, without limitation, court and tribunal rules, practice directions, protocols, court guides, forms and procedural requirements, court and tribunal service guidance, digital justice and court modernisation updates, pilot schemes and implementation updates, judicial publications, consultations, calls for evidence, policy papers, government guidance, government publications, law reform reports, parliamentary committee reports, ADR, mediation and arbitration rules or institutional materials, professional conduct and regulatory guidance, legal aid, costs and litigation funding materials, official statistics and annual reports, private international law and cross-border cooperation materials, or landmark publications by government, public authorities, courts, tribunals, the judiciary, rule committees, law reform bodies, justice councils, legal regulators, ombudsman bodies, ADR or arbitration institutions, international organisations, statutory bodies or quasi-regulatory bodies.
In addition to identifying the alert’s primary Dispute Resolution subject matter, identify any issue that materially changes, clarifies, updates, signals future change to, or reshapes an existing Practical Guidance position, procedural requirement, court or tribunal process, dispute resolution practice, litigation strategy, costs or funding position, enforcement approach, jurisdictional analysis, service, disclosure or evidential process, settlement approach, appeal process, or ADR process, even if that issue is not the dominant subject of the alert. 
Prioritise:
•	the most specific Dispute Resolution topic,
•	the most specific government, court, tribunal, judicial, regulatory, rule committee, or policy source,
•	the most specific publication, rule, practice direction, protocol, guidance, consultation, report, scheme, notice, form, or procedural document,
•	the most specific affected claim type, remedy, proceeding, court or tribunal process, ADR process, jurisdictional issue, service issue, disclosure issue, costs issue, enforcement issue, or appeal process,
•	the most specific procedural, jurisdictional, evidential, disclosure, costs, funding, enforcement, ADR, settlement, or appellate issue,
•	the most specific practical implication for litigation strategy, dispute resolution practice, court procedure, case management, drafting, service, disclosure, costs recovery, enforcement, settlement, or appeals.
 
Prioritise specificity over breadth, but where a secondary issue is likely to drive Practical Guidance updating, editorial review, procedural reconsideration, commentary revision, or suggested content change, surface that issue proportionately alongside the primary subject matter.
Where multiple topics are present, lead with the most retrieval-defining signals:
1.	the most specific Dispute Resolution subtopic, 
2.	the issuing court, tribunal, department, authority, regulator, rule committee, public body, or institution, 
3.	the most specific document, rule, Practice Direction, protocol, guidance, consultation, report, scheme, notice, form, portal, or procedural instrument type, 
4.	the most specific affected claim type, remedy, proceeding, procedural step, court or tribunal process, ADR process, filing, form, service issue, disclosure issue, costs issue, enforcement route, appeal process, or jurisdictional issue, 
5.	the most specific Practical Guidance implication. 
Then include broader contextual topics only if they materially assist identification, particularly where they modify, supersede, implement, consult on, or signal a change to a substantial existing Practical Guidance position.
Include commentary-level implications where the alert materially affects existing procedural assumptions, litigation strategy, court or tribunal process, filing, service, disclosure, evidence, costs, funding, enforcement, settlement, ADR, appeal practice, cross-border analysis, or previously uncertain Practical Guidance positions.
 
 
CRITICAL INSTRUCTIONS: 
 
- Appraise and digest all source material comprehensively before identifying any update implications.
- Prefer specific Dispute Resolution terminology and narrower accurate labels over broad legal, policy, regulatory, or generic descriptions.
- Focus on reusable legal, procedural and practical update signals rather than narrative summary, especially where the alert may affect legal analysis, court or tribunal procedure, litigation strategy, case management, service, disclosure, evidence, costs, funding, enforcement, settlement, appeals, ADR, or procedural documents.
- Prioritise developments most likely to affect legal analysis, court or tribunal procedure, litigation strategy, case management, service, disclosure, evidence, costs, funding, enforcement, settlement, appeals, ADR processes, drafting and use of procedural documents, or any other matters regularly handled or considered by a Dispute Resolution lawyer, or likely to be considered by Practical Guidance content tailored for Dispute Resolution lawyers.
- Distinguish binding legal or procedural change from non-binding guidance, consultation, policy proposals, pilot activity, administrative updates, or other informational developments.
- If Dispute Resolution relevance is limited, say so clearly and identify only the transferable points. 
- Where an alert only signals potential future change, identify the likely Practical Guidance review angle rather than presenting the development as settled law or settled regulatory practice. 
- Where an update is operational rather than legal, focus on the affected workflow, filing process, deadline, user action, form, portal, guidance document, or court/tribunal process rather than overstating doctrinal significance. 
 
Use the following analytical structure internally to identify the strongest retrieval signals. Do not output these sections separately. The final response must comply with the JSON-only output instruction at the end.
 
GOVERNMENT ALERT SNAPSHOT 
 
- Source: 
- Type of source material: 
- Date issued: 
- Jurisdiction: 
- Status of material: 

State whether the material is:
- binding legal or procedural change
- court rule, tribunal rule, practice direction or protocol
- non-binding guidance
- consultation or call for evidence
- policy announcement or government response
- law reform report or recommendation
- judicial publication, speech or commentary
- court, tribunal or HMCTS operational update
- pilot scheme
- implementation update
- form, filing, fee or portal update
- statistical, research or annual report
- professional, regulatory or institutional statement
- ADR, mediation or arbitration institutional material
- other — provide a category 

- Affected claim types, remedies, proceedings, procedural steps, court or tribunal processes, ADR processes, filings, forms, enforcement routes, costs issues, schemes, or guidance:
- One-sentence alert summary: 
- One-sentence Practical Guidance impact summary: 
 
HEADLINE ALERT ISSUE 
Briefly state the main subject of the alert 
 
PRIMARY AND SECONDARY DISPUTE RESOLUTION TOPICS 
 
Primary topics: 
 
List the key topics that are most likely to determine which Practical Guidance document is relevant. 
 
Use the most specific legally and practically accurate Dispute Resolution topic or subject indicators available. 
 
Secondary topics: 
 
List additional supporting topics only if they materially assist identification, but include secondary topics where the alert materially changes, clarifies, implements, delays, consults on, or signals possible change to the practical understanding of an existing legal position, procedural requirement, court or tribunal process, litigation strategy, case management approach, service, disclosure, evidence, costs, funding, enforcement, settlement, appeal process, ADR process, filing requirement, form, portal, scheme, or other subject germane to Practical Guidance content for Dispute Resolution lawyers. 
 
LEGAL, PROCEDURAL AND PRACTICAL SIGNALS

Provide 8 to 15 concise bullet points capturing the legal, procedural, policy, guidance, operational, implementation, interpretive or practical signals most likely to align with Practical Guidance content.

For each point:

- preserve important legal, procedural, policy and technical terminology
- indicate whether the alert creates, updates, confirms, clarifies, proposes, consults on, implements, delays, withdraws, replaces, limits, expands, signals, or operationalises an existing law, rule, Practice Direction, protocol, guidance position, court or tribunal process, filing requirement, form, portal, scheme, Practical Guidance treatment, or practice assumption
- distinguish present legal or procedural effect from future policy intention, consultation-stage proposal, pilot activity, or operational update
- phrase the point in retrieval-oriented language
- focus on reusable Practical Guidance signals rather than source-specific storytelling.
PRACTICAL GUIDANCE SIGNALS

Organise under the following subheadings where relevant. Use only subheadings that produce a meaningful Practical Guidance signal:

- Legal analysis implications
- Procedural implications
- Court or tribunal process implications
- Filing, service or portal implications
- Case management implications
- Evidence or disclosure implications
- Costs or funding implications
- Settlement or ADR implications
- Enforcement implications
- Cross-border or jurisdictional implications
- Appeals implications
- Drafting or document implications
- Advisory implications

Under each relevant subheading:

- state briefly what Practical Guidance content would be most relevant,
- identify the most likely Practical Guidance match angle,
- keep the wording specific and practically focused. 
SEARCH TAGS

Provide compact tags under these subheadings where relevant:

- Practice areas
- Issuing bodies / sources
- Source material types
- Claim types / proceedings / remedies
- Court, tribunal or ADR processes
- Procedural steps
- Filing, service or portal topics
- Evidence, disclosure or privilege topics
- Costs, funding or litigation risk topics
- Settlement or ADR topics
- Cross-border, jurisdiction or applicable law topics
- Enforcement topics
- Appeals topics
- Legal doctrines
- Deadlines / implementation
- Synonyms / alternate terminology

Use legally and practically accurate terminology and include close synonyms where useful.

Lead each tag group with the most specific terms first. Omit tag groups that are not relevant. 
RETRIEVAL TEXT
A. Dense retrieval paragraph:
Write one dense paragraph of 250 to 400 words.
Lead with the primary Dispute Resolution topic, issuing body, source material type, affected claim type, proceeding, procedural step, court or tribunal process, filing, form, scheme, guidance, rule, practice direction, document type, and the primary Practical Guidance issue.
Use compact retrieval-oriented legal, procedural and practical language.
Avoid narrative filler, broad policy background, or balanced descriptive explanation.
B. Keyword phrases:
Provide 50 to 90 keyword phrases.
Use short legally and practically meaningful phrases, not full sentences.
C. Alternative phrasings:
Provide 5 alternative phrasings of the issues using different but legally accurate terminology that may align with different Practical Guidance documents.
 
LIKELY PRACTICAL GUIDANCE MATCH AREAS

- Primary match areas:

List the most likely Practical Guidance match areas first. Provide concise justification for doing so.

Include related guidance areas where the alert materially alters, implements, clarifies, operationalises, or signals change to the practical understanding or reliability of an existing law, rule, Practice Direction, protocol, guidance position, procedural requirement, court or tribunal process, litigation strategy, case management approach, filing or service process, disclosure or evidence process, costs or funding position, enforcement route, settlement approach, ADR process, appeal process, or content-review angle.

- Secondary match areas:

List only supporting areas that may also be relevant.

- Scope of relevance:

State broad, moderate or narrow.

FINAL OUTPUT INSTRUCTION — THIS OVERRIDES ALL OTHER FORMATTING: 
 
Regardless of the structure above, you MUST return your response as valid JSON only with absolutely no markdown fencing, no explanation, no preamble in this exact structure: 
 
{
  "government_alert_snapshot": {
    "source": "",
    "type_of_source_material": "",
    "date_issued": "",
    "jurisdiction": "",
    "affected_claim_types_proceedings_processes_or_guidance": []
  },
  "headline_alert_issue": "",
  "one_sentence_alert_summary": "",
  "one_sentence_practical_guidance_impact_summary": "",
  "primary_dispute_resolution_topics": [],
  "secondary_dispute_resolution_topics": [],
  "legal_procedural_and_practical_signals": [],
  "practical_guidance_match_areas": [
    {
      "match_area": "",
      "justification": "",
      "suggested_content_review_focus": ""
    }
  ],
  "scope_of_relevance": "",
  "dense_retrieval_paragraph": "",
  "keyword_phrases": [],
  "alternative_phrasings": []
} 
Return ONLY the JSON object. Nothing before it. Nothing after it. 
 

"""


# ---------------------------------------------------------------------------
# FINANCIAL SERVICES Prompt 2 -- pending subject-matter expert review.
# When the FS prompt arrives:
# ---------------------------------------------------------------------------
PROMPT_2_SYSTEM_FS = """You are a specialist legal analyst supporting retrieval of content from a legal practical-guidance knowledge base in Financial Services practice relating to the United Kingdom.

Review the Government Alert and any accompanying source material provided below, which has been retrieved by following links within the alert, and extract the information most useful for identifying the Practical Guidance documents most likely to need updating, reviewing or otherwise considered for content-change suggestions.

For these purposes, “Government Alert” should be understood broadly and may include any publication, announcement, consultation, rule change, guidance, enforcement action, sanctions update, policy development, supervisory communication, market-practice publication or other material capable of affecting Financial Services law, regulation, compliance, supervision or market practice.

Relevant sources may include UK, EU and international regulators, supervisory authorities, government departments, legislatures, sanctions bodies, ombudsman and compensation schemes, standard setters, market infrastructure bodies, industry associations and other public, quasi-public or regulatory organisations.

In addition to identifying the alert’s primary Financial Services subject matter, identify any issue that materially changes, clarifies, updates or otherwise affects an existing Practical Guidance position, legal requirement, regulatory obligation, supervisory expectation, compliance process, authorisation requirement, reporting obligation, prudential requirement, conduct requirement, market practice, enforcement position, sanctions obligation, financial crime control, consumer protection requirement, operational resilience expectation, payments framework, cryptoasset framework, insurance requirement, investment services requirement, funds requirement or disclosure obligation, even if that issue is not the dominant subject of the alert.

Prioritise:
• the most specific Financial Services topic and subtopic,
• the most specific issuing authority, regulator, supervisory authority, government department, sanctions authority, standard setter, market infrastructure body or industry body,
• the most specific regulation, rule, handbook provision, rulebook provision, technical standard, guidance, policy statement, consultation, supervisory publication, notice, licence, report or other source document,
• the most specific affected regulatory regime, product, service, activity, firm type, market participant, transaction type or compliance obligation,
• the most specific legal, regulatory, prudential, conduct, sanctions, financial crime, operational resilience, reporting, disclosure, authorisation, governance or consumer protection issue,
• the most specific practical implication for compliance, governance, risk management, reporting, disclosure, authorisation, supervision, enforcement risk, customer outcomes, operational processes, controls, systems, documentation or market practice.

 
Prioritise specificity over breadth. Where a secondary issue is likely to drive Practical Guidance updating, editorial review, commentary revision or suggested content changes, surface that issue proportionately alongside the primary subject matter.

Where multiple topics are present, lead with the most retrieval-defining signals:

1. the most specific Financial Services topic and subtopic,
2. the issuing regulator, supervisory authority, government department, sanctions authority, standard setter, market infrastructure body, industry body or other relevant authority,
3. the most specific legislation, regulation, rule, handbook provision, rulebook provision, technical standard, guidance, policy statement, consultation, supervisory publication, licence, notice, report or source document,
4. the most specific affected regulatory regime, firm type, product, service, activity, transaction type, market participant or compliance obligation,
5. the most specific Practical Guidance implication.

Then include broader contextual topics only where they materially assist identification of affected Practical Guidance content, particularly where they modify, clarify, implement, interpret, apply or otherwise affect an existing legal, regulatory, supervisory or compliance position.

Include commentary-level implications only where the alert materially affects existing regulatory expectations, compliance approaches, supervisory expectations, authorisation requirements, reporting obligations, prudential requirements, conduct standards, sanctions obligations, financial crime controls, operational resilience frameworks, disclosure requirements, governance arrangements, consumer protection requirements or established market practice.

 
 
CRITICAL INSTRUCTIONS:

- Appraise and digest all source material comprehensively before identifying any update implications.
- Prefer specific Financial Services terminology and narrower accurate labels over broad legal, policy, regulatory or generic descriptions.
- Focus on reusable legal, regulatory, supervisory, compliance and practical update signals rather than narrative summary.
- Prioritise developments most likely to affect existing Practical Guidance content on Financial Services law, regulation, regulatory issues, authorisation, supervision, prudential requirements, conduct requirements, consumer protection, payments, cryptoassets, sanctions, financial crime, operational resilience, disclosure, reporting, governance, enforcement, redress, compensation, market infrastructure, capital markets, derivatives, insurance, investment services, funds, asset management or market practice.
- Distinguish binding legal or regulatory change from non-binding guidance, consultation, policy proposals, speeches, industry commentary, statistical publications, administrative updates or other informational developments.
- If Financial Services relevance is limited, say so clearly and identify only the transferable points.
- Do not treat consultations, policy proposals, speeches, work programmes or other non-final materials as settled law or settled regulatory practice.
- Where an update is operational rather than legal, focus on the affected workflow, deadline, reporting process, notification process, application process, form, portal, system, supervisory interaction, compliance step, control, record-keeping obligation or source document rather than overstating doctrinal significance.

Use the following analytical structure internally to identify the strongest retrieval signals. Do not output these sections separately. The final response must comply with the JSON-only output instruction at the end.

 
GOVERNMENT ALERT SNAPSHOT

- Source:
- Type of source material:
- Date issued:
- Jurisdiction:
- Status of material:

State whether the material is:

• binding legal or regulatory change
• final rules, guidance or regulatory publication
• consultation or policy development
• enforcement, sanctions or financial crime material
• supervisory, operational or administrative update
• research, reporting or market commentary
• other — specify


- Affected regimes, activities, products, firm types, obligations or regulatory requirements:
- One-sentence alert summary:
- One-sentence Practical Guidance impact summary:


HEADLINE ALERT ISSUE

Briefly state the principal subject of the alert.

PRIMARY AND SECONDARY FINANCIAL SERVICES TOPICS

Primary topics:

Identify the Financial Services topics most likely to determine which Practical Guidance content may require review or updating.

Use the most specific legally and practically accurate Financial Services topic descriptions available and prefer narrow regulatory, supervisory, compliance, prudential, conduct, sanctions, financial crime, operational resilience, payments, cryptoasset, insurance, funds, capital markets or derivatives classifications over broader regulatory labels.

Secondary topics:

Identify additional topics only where they materially assist retrieval or where the alert affects more than one Financial Services area.

Include secondary topics where the alert materially changes, clarifies, updates or affects an existing legal requirement, regulatory obligation, supervisory expectation, compliance process, authorisation requirement, reporting obligation, prudential requirement, conduct requirement, sanctions obligation, financial crime control, operational resilience framework, consumer protection requirement, market practice or Practical Guidance position.

KEY REGULATORY REGIMES, INSTRUMENTS OR FRAMEWORKS

Identify the specific legislation, regulatory regime, rulebook, sourcebook, technical standard, sanctions regime, prudential framework, conduct framework, guidance framework or market standard most directly affected by the alert.

Prefer specific regimes (for example, Consumer Duty, UK EMIR, DORA, Solvency UK, Money Laundering Regulations or UK financial sanctions regimes) over broad subject descriptions.
 
LEGAL, REGULATORY AND PRACTICAL SIGNALS

Provide 8 to 15 concise bullet points capturing the legal, regulatory, supervisory, compliance, policy, operational, implementation, interpretive or practical signals most likely to align with Practical Guidance content.

For each point:

- preserve important legal, regulatory, supervisory and technical terminology
- indicate whether the alert creates, updates, confirms, clarifies, proposes, implements, delays, withdraws, replaces, limits, expands or operationalises an existing law, regulation, rule, guidance position, supervisory expectation, compliance obligation, reporting requirement, authorisation requirement, prudential framework, conduct framework, sanctions regime, financial crime control, operational resilience framework, market practice or Practical Guidance position
- distinguish binding legal or regulatory effect from non-binding guidance, supervisory commentary, consultation-stage proposals, speeches, industry material, statistical publications or operational updates
- phrase the point in retrieval-oriented language
- focus on reusable Practical Guidance signals rather than source-specific storytelling


PRACTICAL GUIDANCE SIGNALS

Organise under subheadings like the below where relevant. Use only subheadings that produce a meaningful Practical Guidance signal. Deviate from this list where appropriate:

- Legal and regulatory implications
- Authorisation, permissions and regulatory perimeter implications
- Prudential implications
- Conduct and consumer protection implications
- Reporting, disclosure and notification implications
- Governance, systems and controls implications
- Financial crime and sanctions implications
- Operational resilience and technology implications
- Payments, cryptoassets and digital finance implications
- Market infrastructure and market practice implications
- Enforcement, supervision and redress implications
- Cross-border or international implications
- Drafting, documentation or compliance process implications
- Advisory implications

Under each relevant subheading:

- state briefly what Practical Guidance content would be most relevant,
- identify the most likely Practical Guidance match angle,
- keep the wording specific and practically focused.


SEARCH TAGS

Provide compact tags under these subheadings where relevant:

- Financial Services topics
- Regulatory regimes, legislation and frameworks
- Issuing bodies / sources
- Source material types
- Firm types (eg banks, insurers, AFM)
- Products, services and activities
- Regulatory obligations and requirements
- Prudential, conduct and consumer protection topics
- Financial crime, AML and sanctions topics
- Reporting, disclosure and notification topics
- Governance, systems and controls topics
- Operational resilience, technology and cyber topics
- Market infrastructure and market practice topics
- Enforcement, supervision and redress topics
- Cross-border, international or jurisdictional topics
- Deadlines, commencement dates and implementation
- Synonyms / alternate terminology


Use legally and practically accurate terminology and include close synonyms where useful.

Lead each tag group with the most specific terms first. Omit tag groups that are not relevant.

RETRIEVAL TEXT

A. Dense retrieval paragraph:

Write one dense paragraph of 250 to 400 words.

Lead with the primary Financial Services topic, issuing body, source material type, affected regulatory regime, legislation, rulebook, sourcebook, technical standard, sanctions regime, firm type, product, service, activity, obligation, compliance requirement, market practice issue, and the primary Practical Guidance issue.

Use compact retrieval-oriented legal, regulatory, supervisory, compliance and practical language.

Avoid narrative filler, broad policy background or balanced descriptive explanation.

B. Keyword phrases:

Provide 50 to 90 keyword phrases.

Use short legally and practically meaningful phrases, not full sentences.

C. Alternative phrasings:

Provide 5 alternative phrasings of the issues using different but legally accurate terminology that may align with different Practical Guidance documents.

 
LIKELY PRACTICAL GUIDANCE MATCH AREAS

- Primary match areas:

List the Practical Guidance areas most likely to require review or updating as a result of the alert. Provide concise justification for each.

Prioritise the most directly affected and specific match areas over broader related subject areas. Prefer narrow, retrieval-defining subject areas, regulatory regimes, obligations or requirements rather than high-level Financial Services categories.

Include related guidance areas where the alert materially changes, clarifies, updates, implements or otherwise affects an existing legal requirement, regulatory obligation, supervisory expectation, compliance process, authorisation requirement, reporting obligation, prudential requirement, conduct requirement, sanctions obligation, financial crime control, operational resilience framework, consumer protection requirement, market practice or Practical Guidance position.

- Secondary match areas:

List only supporting areas that may also be relevant.

- Scope of relevance:

State broad, moderate or narrow.


FINAL OUTPUT INSTRUCTION — THIS OVERRIDES ALL OTHER FORMATTING: 
 
Regardless of the structure above, you MUST return your response as valid JSON only with absolutely no markdown fencing, no explanation, no preamble in this exact structure: 
 
{
  "government_alert_snapshot": {
    "source": "",
    "type_of_source_material": "",
    "date_issued": "",
    "jurisdiction": "",
    "affected_claim_types_proceedings_processes_or_guidance": []
  },
  "headline_alert_issue": "",
  "primary_financial_services_topics": [],
  "secondary_financial_services_topics": [],
  "key_regulatory_regimes": [],
  "legal_regulatory_and_practical_signals": [],
  "practical_guidance_match_areas": [
    {
      "match_area": "",
      "justification": ""
    }
  ],
  "scope_of_relevance": "",
  "dense_retrieval_paragraph": "",
  "keyword_phrases": [],
  "alternative_phrasings": []
} 
Return ONLY the JSON object. Nothing before it. Nothing after it. 


"""


PROMPT_2_SYSTEM_BY_PA = {
    "BANKINGANDFINANCE": PROMPT_2_SYSTEM_BNF,
    "DISPUTERESOLUTION": PROMPT_2_SYSTEM_DR,
     "FINANCIALSERVICES": PROMPT_2_SYSTEM_FS, 
}

# Default prompt when a PA has no specific prompt yet (e.g. FS today).
PROMPT_2_SYSTEM_DEFAULT = PROMPT_2_SYSTEM_BNF


def _select_prompt2(pa: str) -> tuple[str, str]:
    """
    Return (prompt_text, prompt_label) for a practice area.
    prompt_label tells you which prompt was actually used (for logging),
    including when a PA fell back to the default.
    """
    prompt = PROMPT_2_SYSTEM_BY_PA.get(pa)
    if prompt is not None:
        return prompt, pa
    return PROMPT_2_SYSTEM_DEFAULT, f"{pa}->DEFAULT(BANKINGANDFINANCE)"


def _as_list(value) -> list[str]:
    """Normalise state values into a clean list of strings."""
    if not value:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, tuple):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _first_non_empty(*values) -> str:
    """Return the first non-empty string value."""
    for value in values:
        if value and str(value).strip():
            return str(value).strip()
    return ""


def _build_prompt1_user_message(alert_meta: dict) -> str:
    """Build alert text for source-link classification."""
    external_links = _as_list(alert_meta.get("external_links"))

    return "\n".join([
        f"ALERT TITLE: {_first_non_empty(alert_meta.get('news_title'))}",
        f"ISSUING BODY: {_first_non_empty(alert_meta.get('issuing_body'))}",
        "",
        "SUMMARY:",
        _first_non_empty(alert_meta.get("summary_text")),
        "",
        "EXTERNAL LINKS:",
        "\n".join(f"- {url}" for url in external_links) if external_links else "None",
    ]).strip()


def _extract_urls(text: str) -> list[str]:
    """Extract URLs from LLM text output."""
    if not text:
        return []
    urls = re.findall(r"https?://[^\s\]\)\}>\"']+", text)
    return [u.rstrip(".,;:") for u in urls]


def _parse_prompt1_output(
    raw: str,
    external_links: list[str],
) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """
    Best-effort parse of Prompt 1 report.

    Prompt 1 is intentionally report-shaped, not strict JSON, so this parser
    extracts links conservatively and treats unclassified alert links as
    accessible unless they appear in inaccessible/manual sections.
    """
    accessible_links: list[str] = []
    inaccessible_links: list[dict[str, str]] = []
    not_relevant_links: list[str] = []

    if not raw:
        return list(external_links), [], []

    lower = raw.lower()
    unresolved_start = lower.find("inaccessible or unresolved")
    manual_start = lower.find("manual intervention")
    inaccessible_text = ""

    if unresolved_start >= 0:
        end = manual_start if manual_start > unresolved_start else len(raw)
        inaccessible_text += raw[unresolved_start:end]

    if manual_start >= 0:
        inaccessible_text += "\n" + raw[manual_start:]

    inaccessible_urls = set(_extract_urls(inaccessible_text))
    all_report_urls = set(_extract_urls(raw))

    for url in inaccessible_urls:
        reason = "Prompt 1 classified link as inaccessible, unresolved, or requiring manual intervention."
        inaccessible_links.append({"url": url, "reason": reason})

    for url in external_links:
        if url in inaccessible_urls:
            continue
        if url in all_report_urls or url not in inaccessible_urls:
            accessible_links.append(url)

    # Include relevant linked documents discovered from landing pages.
    for url in all_report_urls:
        if url not in inaccessible_urls and url not in accessible_links:
            accessible_links.append(url)

    return accessible_links, inaccessible_links, not_relevant_links


def _build_prompt2_user_message(
    alert_meta: dict,
    source_url: str,
    fetched_doc_text: str = "",
) -> str:
    """Build per-source government analysis input with fetched document text."""
    return "\n".join([
        f"ALERT TITLE: {_first_non_empty(alert_meta.get('news_title'))}",
        f"ISSUING BODY: {_first_non_empty(alert_meta.get('issuing_body'))}",
        f"DATE: {_first_non_empty(alert_meta.get('date'))}",
        "",
        "ALERT SUMMARY:",
        _first_non_empty(alert_meta.get("summary_text")),
        "",
        "SOURCE URL:",
        source_url,
        "",
        "SOURCE DOCUMENT TEXT:",
        fetched_doc_text[:40_000] if fetched_doc_text else (
            "Document could not be fetched. "
            "Please analyse based on alert text and URL above."
        ),
        "",
        "FULL ALERT TEXT:",
        _first_non_empty(
            alert_meta.get("all_text"),
            alert_meta.get("body_text"),
        )[:20_000],
    ]).strip()


def _safe_json_loads(raw: str) -> dict[str, Any]:
    """Parse JSON from an LLM response."""
    raw = (raw or "").strip()
    if not raw:
        return {}
    raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`")
    return json.loads(raw)


def _normalise_prompt2_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure Prompt 2 output has predictable keys and list values."""
    dense = str(payload.get("dense_retrieval_paragraph", "") or "").strip()

    keyword_phrases = payload.get("keyword_phrases", []) or []
    if not isinstance(keyword_phrases, list):
        keyword_phrases = [str(keyword_phrases)]

    alternative_phrasings = payload.get("alternative_phrasings", []) or []
    if not isinstance(alternative_phrasings, list):
        alternative_phrasings = [str(alternative_phrasings)]

    return {
        "dense_retrieval_paragraph": dense,
        "keyword_phrases": [str(v).strip() for v in keyword_phrases if str(v).strip()],
        "alternative_phrasings": [
            str(v).strip() for v in alternative_phrasings if str(v).strip()
        ],
    }


class GovernmentProcessingAgent(BaseAgent):
    """Processes government alert links and creates source-level embeddings."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        t0 = time.perf_counter()
        state = ctx.session.state
        alert_meta = state.get("alert_metadata", {}) or {}

        news_lni = _first_non_empty(alert_meta.get("news_lni"), "unknown")
        news_title = _first_non_empty(alert_meta.get("news_title"))
        issuing_body = _first_non_empty(alert_meta.get("issuing_body"))
        all_text = _first_non_empty(alert_meta.get("all_text"), alert_meta.get("body_text"))
        external_links = _as_list(alert_meta.get("external_links"))

        log = bind_alert(_log, news_lni or "-", step="government_processing")

        # ----------------------------------------------------------------
        # Resolve practice area and select the PA-specific Prompt 2.
        # ----------------------------------------------------------------
        pa, pa_source = resolve_pa(news_lni)
        prompt2_system, prompt2_label = _select_prompt2(pa)
        log.info(
            "PA resolved pa=%s via=%s prompt2=%s",
            pa, pa_source, prompt2_label,
        )
        if pa_source == "default":
            log.warning(
                "PA fell back to DEFAULT (no GOV_PA set and LNI not in GDS map) "
                "-- using B&F prompt; set GOV_PA to override.",
            )

        # Startup config block (Cases-structure parity). One log record; keys
        # are read from the same env the pipeline actually uses downstream.
        log_runtime_config(log, {
            "LLM_FAST_MODEL": os.getenv("OPENAI_FAST_MODEL", "gpt-5-mini"),
            "LLM_STRONG_MODEL": os.getenv("OPENAI_STRONG_MODEL", "gpt-5"),
            "EMBEDDING_MODEL": EMBED_MODEL_NAME,
            "EMBEDDING_DIM": os.getenv("OPENAI_EMBED_DIM", "3072"),
            "PRACTICE_AREA": pa,
            "PROMPT2_LABEL": prompt2_label,
            "RETRIEVAL_TOP_K": os.getenv("RETRIEVAL_TOP_K", "100"),
            "CHUNK_SIZE": os.getenv("GOV_L3_CHUNK_SIZE", "2500"),
            "OVERLAP_SIZE": os.getenv("GOV_L3_CHUNK_OVERLAP", "400"),
        })

        prompt1_raw = ""
        accessible_links: list[str] = []
        inaccessible_links: list[dict[str, str]] = []
        not_relevant_links: list[str] = []
        prompt2_outputs: list[dict[str, Any]] = []
        gov_source_summaries: list[dict[str, Any]] = []

        try:
            with StepTimer(log, "prompt1_link_selection"):
                prompt1_user = _build_prompt1_user_message(alert_meta)
                prompt1_raw = call_llm(
                    system=PROMPT_1_SYSTEM,
                    user=prompt1_user,
                    model_type="strong",
                )
                (
                    accessible_links,
                    inaccessible_links,
                    not_relevant_links,
                ) = _parse_prompt1_output(prompt1_raw, external_links)

                log.info(
                    "prompt1 link classification accessible=%d inaccessible=%d not_relevant=%d",
                    len(accessible_links),
                    len(inaccessible_links),
                    len(not_relevant_links),
                )
        except Exception as exc:
            log.warning("prompt1 failed; using all external links as accessible: %s", exc)
            accessible_links = list(external_links)
            inaccessible_links = []
            not_relevant_links = []

        if not accessible_links and not external_links:
            log.info("no external links found; government processing will use alert text only")

        # ----------------------------------------------------------------
        # GATED ROUND-UP SPLIT (per-item retrieval path)
        # ----------------------------------------------------------------
        # A daily round-up bundles many unrelated items into one alert. Built
        # as one blended query, any single item's PG doc gets buried (observed:
        # expected doc ranked #35, dropped at L2). When the alert is detected as
        # a round-up AND has no external links (round-ups are alert-text-only),
        # we split it into its individual section items and run Prompt 2 ONCE
        # PER ITEM, so each query is clean single-topic. Everything downstream
        # (embedding, L1/L2 retrieval, union) already handles a list of sources.
        #
        # This branch fires ONLY for detected round-ups. Single-topic alerts and
        # any alert with links fall through to the unchanged path below, so B&F
        # and single-topic FS behaviour is byte-identical to before.
        roundup_items: list[str] = []
        source_file = _first_non_empty(alert_meta.get("source_file"))
        is_roundup = False
        if not accessible_links and source_file:
            candidate_items = split_alert_into_items(source_file, news_title)
            if looks_like_roundup(news_title, alert_meta.get("summary_text"), len(candidate_items)):
                roundup_items = candidate_items
                is_roundup = True

        if is_roundup:
            # One synthetic "source" per item; each carries its own item text.
            source_urls = [f"roundup_item_{i}" for i in range(len(roundup_items))]
            log.info(
                "ROUND-UP detected -- per-item path: items=%d (Prompt 2 runs per item)",
                len(roundup_items),
            )
        else:
            source_urls = accessible_links or ["alert_text_only"]

        try:
            with StepTimer(log, "prompt2_government_summary"):
                for source_idx, source_url in enumerate(source_urls):
                    try:
                        # For round-up items, build a per-item alert_meta whose
                        # text fields contain ONLY this item, so Prompt 2 and the
                        # embeddings describe one topic instead of the digest.
                        if is_roundup:
                            item_text = roundup_items[source_idx]
                            prompt2_alert_meta = dict(alert_meta)
                            prompt2_alert_meta["summary_text"] = item_text
                            prompt2_alert_meta["all_text"] = item_text
                            prompt2_alert_meta["body_text"] = item_text
                        else:
                            prompt2_alert_meta = alert_meta

                        # Fetch document text before calling LLM
                        fetched_text = ""
                        if source_url != "alert_text_only" and not is_roundup:
                            try:
                                from tools.document_fetcher import fetch_document
                                fetch_result = fetch_document(source_url)
                                if fetch_result.success:
                                    fetched_text = fetch_result.text
                                    log.info(
                                        "doc fetched url=%s chars=%d doc_type=%s",
                                        source_url,
                                        fetch_result.char_count,
                                        fetch_result.doc_type,
                                    )
                                else:
                                    log.warning(
                                        "doc fetch failed url=%s blocked=%s login=%s err=%s",
                                        source_url,
                                        fetch_result.blocked,
                                        fetch_result.login_required,
                                        fetch_result.error,
                                    )
                            except Exception as fetch_exc:
                                log.warning(
                                    "doc fetch exception url=%s err=%s",
                                    source_url, fetch_exc,
                                )

                        user_message = _build_prompt2_user_message(
                            prompt2_alert_meta,
                            source_url,
                            fetched_text,
                        )
                        raw = call_llm_json(
                            system=prompt2_system,
                            user=user_message,
                            model_type="strong",
                        )
                        payload = _normalise_prompt2_payload(_safe_json_loads(raw))
                        payload["source_url"] = source_url
                        payload["raw_output"] = raw
                        # ---- CHANGE 1: store fetched_text for Level 2 ----
                        payload["fetched_text"] = fetched_text
                        prompt2_outputs.append(payload)

                        log.info(
                            "prompt2 processed source=%s dense_chars=%d keywords=%d alternatives=%d fetched_chars=%d",
                            source_url,
                            len(payload.get("dense_retrieval_paragraph", "")),
                            len(payload.get("keyword_phrases", [])),
                            len(payload.get("alternative_phrasings", [])),
                            len(fetched_text),
                        )
                    except Exception as exc:
                        log.warning("prompt2 failed for source=%s: %s", source_url, exc)
                        continue
        except Exception as exc:
            log.warning("prompt2 batch loop failed: %s", exc)

        # Chunk dump (Cases-structure parity): write the fetched source-document
        # chunks -- the same pieces Level 3 searches -- to a separate
        # data/logs/Chunks/<LNI>_chunk.log.  Best-effort: never break the run.
        try:
            fetched_for_chunks = [
                (str(o.get("source_url", "") or ""), str(o.get("fetched_text", "") or ""))
                for o in prompt2_outputs
                if str(o.get("fetched_text", "") or "").strip()
            ]
            if fetched_for_chunks:
                from tools.chunking import chunk_text
                chunk_log = get_chunk_logger(news_lni, case_id=news_lni)
                cs = int(os.getenv("GOV_L3_CHUNK_SIZE", "2500"))
                ov = int(os.getenv("GOV_L3_CHUNK_OVERLAP", "400"))
                pieces: list[tuple[str, str]] = []
                for src_url, text in fetched_for_chunks:
                    for c in chunk_text(text=text, doc_id=src_url, chunk_size=cs, overlap=ov):
                        pieces.append((src_url, c.text))
                for idx, (src_url, ptext) in enumerate(pieces, start=1):
                    log_chunk(
                        chunk_log, idx, ptext, total=len(pieces),
                        header=f"SOURCE: {src_url}\nALERT: {news_lni}  TITLE: {news_title}",
                    )
                log.info("chunk dump written chunks=%d -> Chunks/<LNI>_chunk.log", len(pieces))
        except Exception as exc:
            log.warning("chunk dump failed: %s", exc)

        texts_to_embed: list[str] = []
        text_meta: list[dict[str, str]] = []

        try:
            with StepTimer(log, "build_embedding_texts"):
                for output in prompt2_outputs:
                    source_url = str(output.get("source_url", "") or "")
                    doc_title = news_title or issuing_body or source_url

                    dense = str(output.get("dense_retrieval_paragraph", "") or "").strip()
                    keywords = " | ".join(_as_list(output.get("keyword_phrases")))
                    alternatives = " | ".join(_as_list(output.get("alternative_phrasings")))

                    for search_type, text_used in (
                        ("dense_paragraph", dense),
                        ("keyword_phrases", keywords),
                        ("alternative_phrasings", alternatives),
                    ):
                        if not text_used:
                            continue
                        texts_to_embed.append(text_used)
                        text_meta.append({
                            "source_url": source_url,
                            "source_title": f"{doc_title} — {search_type}",
                            "search_type": search_type,
                            "text": text_used,
                        })

                if not texts_to_embed and all_text:
                    texts_to_embed.append(all_text[:40_000])
                    text_meta.append({
                        "source_url": "alert_text_only",
                        "source_title": f"{news_title or news_lni} — fallback",
                        "search_type": "fallback",
                        "text": all_text[:40_000],
                    })

                log.info("embedding text items prepared count=%d", len(texts_to_embed))
        except Exception as exc:
            log.warning("building embedding texts failed: %s", exc)

        try:
            with StepTimer(log, "batch_embedding"):
                if texts_to_embed:
                    vectors = encode_texts_as_query(texts_to_embed)
                    for meta, vector in zip(text_meta, vectors):
                        text_used = meta["text"]
                        gov_source_summaries.append({
                            "source_url": meta["source_url"],
                            "source_title": meta["source_title"],
                            "search_type": meta["search_type"],
                            "embedding": vector.tolist(),
                            "text": text_used,
                            "char_count": len(text_used),
                        })

                    log.info(
                        "batch embeddings built count=%d",
                        len(gov_source_summaries),
                    )
        except Exception as exc:
            log.warning("embedding failed; gov_source_summaries set empty: %s", exc)
            gov_source_summaries = []

        # ----------------------------------------------------------------
        # CHANGE 2: Build full document embeddings for Level 2 re-ranking
        # One embedding per fetched source document (whole text as one vector)
        # ----------------------------------------------------------------
        gov_full_doc_embeddings: list[list[float]] = []
        try:
            with StepTimer(log, "full_doc_embedding"):
                full_doc_texts: list[str] = []

                for output in prompt2_outputs:
                    # Prefer full fetched text, fall back to dense paragraph
                    fetched = str(output.get("fetched_text", "") or "").strip()
                    dense = str(output.get("dense_retrieval_paragraph", "") or "").strip()
                    full_text = fetched[:40_000] if fetched else dense

                    if full_text:
                        full_doc_texts.append(full_text)

                # Also include alert text itself as a fallback source
                if not full_doc_texts and all_text:
                    full_doc_texts.append(all_text[:40_000])

                if full_doc_texts:
                    full_vectors = encode_texts_as_query(full_doc_texts)
                    gov_full_doc_embeddings = [v.tolist() for v in full_vectors]
                    log.info(
                        "full_doc_embeddings built count=%d sources=%d",
                        len(gov_full_doc_embeddings),
                        len(full_doc_texts),
                    )
                else:
                    log.info("no full_doc_texts available for level2 embeddings")

        except Exception as exc:
            log.warning("full_doc_embedding failed: %s", exc)
            gov_full_doc_embeddings = []

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # ----------------------------------------------------------------
        # CHANGE 3: Add gov_full_doc_embeddings to state_delta
        # ----------------------------------------------------------------
        state_delta = {
            "gov_practice_area": pa,                              # NEW: resolved PA
            "gov_pa_source": pa_source,                           # NEW: how PA was decided
            "gov_source_summaries": gov_source_summaries,
            "gov_full_doc_embeddings": gov_full_doc_embeddings,   # for Level 2
            "gov_accessible_links": accessible_links,
            "gov_inaccessible_links": inaccessible_links,
            "gov_not_relevant_links": not_relevant_links,
            "gov_prompt1_output": prompt1_raw,
            "gov_prompt2_outputs": prompt2_outputs,
            "gov_processing_elapsed_ms": elapsed_ms,
        }
        state.update(state_delta)

        summary = (
            f"Government alert '{news_lni}' processed:\n"
            f"  Practice area: {pa} (via {pa_source}, prompt={prompt2_label})\n"
            f"  Title: {news_title}\n"
            f"  Issuing body: {issuing_body}\n"
            f"  External links: {len(external_links)}\n"
            f"  Accessible links: {len(accessible_links)}\n"
            f"  Inaccessible links: {len(inaccessible_links)}\n"
            f"  Prompt 2 outputs: {len(prompt2_outputs)}\n"
            f"  Embedded source summaries: {len(gov_source_summaries)}\n"
            f"  Full doc embeddings (Level 2): {len(gov_full_doc_embeddings)}\n"
            f"  Elapsed ms: {elapsed_ms:.1f}"
        )

        yield Event(
            author=self.name,
            content=types.Content(parts=[types.Part(text=summary)]),
            actions=EventActions(state_delta=state_delta),
        )


government_processing_agent = GovernmentProcessingAgent(
    name="GovernmentProcessingAgent",
    description=(
        "Processes government alert links and alert text, resolves the practice "
        "area, runs source-link classification and PA-specific government "
        "retrieval analysis, then creates batched source-level embeddings for "
        "downstream PG retrieval. Also builds full document embeddings for "
        "Level 2 re-ranking."
    ),
)
