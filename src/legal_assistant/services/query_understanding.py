"""Query understanding: normalization, expansion, intent detection."""

import logging
import re

logger = logging.getLogger(__name__)


class QueryUnderstandingService:
    """Lightweight query understanding for legal queries."""

    SYNONYMS = {
        "fir": ["first information report", "police complaint"],
        "bail": ["release on bail", "anticipatory bail"],
        "divorce": ["talaq", "marriage dissolution"],
        "property": ["land", "real estate"],
    }

    def normalize(self, query: str) -> str:
        q = query.strip().lower()
        q = re.sub(r"\s+", " ", q)
        return q

    def expand(self, query: str) -> list[str]:
        q = self.normalize(query)
        variants = [q]
        for key, syns in self.SYNONYMS.items():
            if key in q:
                for s in syns:
                    variants.append(q.replace(key, s))
        # dedup
        seen = set()
        out = []
        for v in variants:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out

    def detect_intent(self, query: str) -> str:
        q = self.normalize(query)
        if any(w in q for w in ["define", "what is", "meaning"]):
            return "definition"
        if any(w in q for w in ["how to", "procedure", "process"]):
            return "procedure"
        if any(w in q for w in ["case", "judgment", "precedent"]):
            return "case_search"
        return "general"

    CASUAL_GREETINGS = (
        "hello",
        "hi",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you",
        "how are you doing",
        "how's it going",
        "how are things",
        "thanks",
        "thank you",
        "bye",
        "good night",
        "see you",
        "sup",
        "yo",
    )

    LEGAL_KEYWORDS = (
        "act",
        "section",
        "law",
        "legal",
        "bail",
        "divorce",
        "marriage",
        "property",
        "contract",
        "crime",
        "criminal",
        "penalty",
        "fir",
        "police",
        "court",
        "complaint",
        "land",
        "labor",
        "labour",
        "tax",
        "inherit",
        "testament",
        "succession",
        "wills",
        "accident",
        "traffic",
        "cyber",
        "digital security",
        "child",
        "women",
        "protection",
        "rights",
        "lawsuit",
        "judgment",
        "precedent",
        "suing",
    )

    def is_casual(self, query: str) -> bool:
        """Return True for small-talk that should bypass legal RAG."""
        q = self.normalize(query)
        is_greeting = False
        for greeting in self.CASUAL_GREETINGS:
            if " " in greeting:
                if greeting in q:
                    is_greeting = True
                    break
            if re.search(rf"\b{re.escape(greeting)}\b", q):
                is_greeting = True
                break
        if not is_greeting:
            return False
        return not any(keyword in q for keyword in self.LEGAL_KEYWORDS)

    def rewrite(self, query: str) -> str:
        q = self.normalize(query)
        # Capitalize first letter for LLM prompt usage
        return q[0].upper() + q[1:] if q else q
