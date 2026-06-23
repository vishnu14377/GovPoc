"""
tools/xml_namespaces.py -- XML namespace URIs of the source corpus schema
=========================================================================
The parsers in tools/xml_parsers.py recognise court cases and PG documents,
and read jurisdiction and identifier metadata, by fully qualified XML names.
These URIs must match the namespaces declared in your corpus XML exactly, or
detection and metadata extraction silently return nothing.

The defaults are the namespaces of the corpus schema this proof of concept
was built against. If your corpus uses a different schema, override any of
them with the environment variable named next to it.
"""

from __future__ import annotations

import os


def _ns(env_var: str, default: str) -> str:
    """Return the env override for a namespace URI, or the schema default."""
    return (os.getenv(env_var, "") or "").strip() or default


# Shared document metadata (identifier-scheme attributes).
NS_METADATA = _ns(
    "XML_NS_METADATA",
    "http://www.lexisnexis.com/xmlschemas/content/shared/lexisnexis-metadata/1/",
)
# Jurisdiction information (<jurisinfo:system>).
NS_JURISINFO = _ns(
    "XML_NS_JURISINFO",
    "http://www.lexisnexis.com/xmlschemas/content/legal/jurisdiction-info/1/",
)
# Court-case document root.
NS_COURTCASE = _ns(
    "XML_NS_COURTCASE",
    "http://www.lexisnexis.com/xmlschemas/content/legal/courtcase/1/",
)
# PG document roots: precedent and practice-note ("kh") variants.
NS_PG_PREC = _ns(
    "XML_NS_PG_PRECEDENT",
    "http://www.lexisnexis.com/namespace/uk/precedent",
)
NS_PG_KH = _ns(
    "XML_NS_PG_KH",
    "http://www.lexisnexis.com/namespace/uk/kh",
)

__all__ = ["NS_METADATA", "NS_JURISINFO", "NS_COURTCASE", "NS_PG_PREC", "NS_PG_KH"]
