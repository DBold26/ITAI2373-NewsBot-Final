from collections import Counter
import spacy
from config.settings import SPACY_MODEL_NAME


class EntityRelationshipExtractor:
    """
    Extracts named entities (PERSON, ORG, GPE, MONEY, DATE) and Subject-Verb-Object
    relationships using spaCy dependency parsing.
    """

    TARGET_LABELS = {"PERSON", "ORG", "GPE", "MONEY", "DATE", "EVENT"}

    def __init__(self, model_name: str = SPACY_MODEL_NAME):
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            from spacy.cli import download
            download(model_name)
            self.nlp = spacy.load(model_name)

    def extract_entities(self, text: str) -> dict:
        """Extract deduplicated entities, frequency counts, and entity-type summaries."""
        doc = self.nlp(text)
        entities = []
        seen = set()
        type_counts = Counter()

        for ent in doc.ents:
            if ent.label_ in self.TARGET_LABELS:
                clean_ent = ent.text.strip()
                type_counts[ent.label_] += 1
                key = (clean_ent.lower(), ent.label_)
                if key not in seen and len(clean_ent) > 1:
                    seen.add(key)
                    entities.append({
                        "text": clean_ent,
                        "label": ent.label_,
                        "description": spacy.explain(ent.label_) or ent.label_,
                    })

        return {
            "entities": entities,
            "total_count": sum(type_counts.values()),
            "type_distribution": dict(type_counts),
        }

    def extract_relationships(self, text: str) -> list:
        """Extract Subject-Verb-Object triples linking key actors and actions."""
        doc = self.nlp(text)
        relationships = []

        for token in doc:
            if token.pos_ == "VERB":
                subjects = [
                    child for child in token.children
                    if child.dep_ in ("nsubj", "nsubjpass")
                ]
                objects = [
                    child for child in token.children
                    if child.dep_ in ("dobj", "pobj", "attr")
                ]
                for subj in subjects:
                    for obj in objects:
                        subj_phrase = " ".join(t.text for t in subj.subtree).strip()
                        obj_phrase = " ".join(t.text for t in obj.subtree).strip()
                        if 1 <= len(subj_phrase.split()) <= 5 and 1 <= len(obj_phrase.split()) <= 6:
                            relationships.append({
                                "subject": subj_phrase,
                                "action": token.lemma_,
                                "object": obj_phrase,
                            })

        return relationships[:10]