"""Test script for the trained BPE tokenizer."""

from src.tokenizer import FabulisteTokenizer
from src.config import SPECIAL_TOKENS

TOKENIZER_PATH = "tokenizer"


def test_load():
    tok = FabulisteTokenizer(TOKENIZER_PATH)
    print(f"[OK] Tokenizer loaded — vocab size: {tok.vocab_size}")
    assert tok.vocab_size > 0
    return tok


def test_special_tokens(tok: FabulisteTokenizer):
    print("\n--- Special tokens ---")
    for name, surface in SPECIAL_TOKENS.items():
        tid = tok.special_token_id(name)
        assert tid is not None, f"Special token '{name}' not found in vocabulary"
        print(f"  {surface:15s} → id {tid}")
    print("[OK] All special tokens present in vocabulary")


def test_encode_decode(tok: FabulisteTokenizer):
    print("\n--- Encode / Decode round-trip ---")
    samples = [
        "Bonjour le monde !",
        "La Fontaine est un fabuliste français.",
        "Le Corbeau et le Renard",
        "Maître Corbeau, sur un arbre perché,\nTenait en son bec un fromage.",
        "Tout flatteur vit aux dépens de celui qui l'écoute.",
    ]
    for text in samples:
        ids = tok.encode(text)
        decoded = tok.decode(ids)
        ratio = len(text) / len(ids) if ids else 0
        assert len(ids) > 0, f"Encoding produced no tokens for: {text!r}"
        assert decoded.strip() == text.strip(), (
            f"Round-trip mismatch:\n  original: {text!r}\n  decoded:  {decoded!r}"
        )
        print(f"  \"{text[:50]}{'…' if len(text)>50 else ''}\"")
        print(f"    → {len(ids)} tokens (ratio {ratio:.2f} chars/token)")
    print("[OK] All round-trip checks passed")


def test_encode_fable(tok: FabulisteTokenizer):
    print("\n--- Encode fable structure ---")
    titre = "Le Corbeau et le Renard"
    fable = (
        "Maître Corbeau, sur un arbre perché,\n"
        "Tenait en son bec un fromage."
    )
    morale = "Tout flatteur vit aux dépens de celui qui l'écoute."
    intention = "la flatterie"

    ids = tok.encode_fable(titre=titre, fable=fable, morale=morale, intention=intention)
    assert ids[0] == tok.bos_id, "First token must be BOS"
    assert ids[-1] == tok.eos_id, "Last token must be EOS"
    assert tok.special_token_id("titre") in ids
    assert tok.special_token_id("fable") in ids
    assert tok.special_token_id("morale") in ids
    assert tok.special_token_id("intention") in ids

    decoded = tok.decode(ids, skip_special_tokens=False)
    print(f"  Encoded fable: {len(ids)} tokens")
    print(f"  Decoded:\n    {decoded[:200]}{'…' if len(decoded)>200 else ''}")

    # Without intention
    ids_no_intent = tok.encode_fable(titre=titre, fable=fable, morale=morale)
    assert tok.special_token_id("intention") not in ids_no_intent
    print(f"  Without intention: {len(ids_no_intent)} tokens")
    print("[OK] Fable encoding structure correct")


def test_no_unk(tok: FabulisteTokenizer):
    print("\n--- No UNK tokens ---")
    french_text = (
        "À côté du château, l'écureuil grimpait l'arbre œuvrant à sa récolte. "
        "Les haïkus étaient écrits en français — quelle élégance !"
    )
    ids = tok.encode(french_text)
    decoded = tok.decode(ids)
    # BPE shouldn't produce UNK for valid UTF-8 text
    assert "<unk>" not in decoded.lower(), f"UNK token found in decoded text: {decoded!r}"
    print(f"  French with accents/special chars: {len(ids)} tokens")
    print("[OK] No UNK tokens produced")


def test_compression_ratio(tok: FabulisteTokenizer):
    print("\n--- Compression ratio ---")
    long_text = (
        "Maître Corbeau, sur un arbre perché, tenait en son bec un fromage. "
        "Maître Renard, par l'odeur alléché, lui tint à peu près ce langage : "
        "« Hé ! bonjour, Monsieur du Corbeau. Que vous êtes joli ! que vous me "
        "semblez beau ! Sans mentir, si votre ramage se rapporte à votre plumage, "
        "vous êtes le Phénix des hôtes de ces bois. » À ces mots le Corbeau ne "
        "se sent pas de joie ; et pour montrer sa belle voix, il ouvre un large "
        "bec, laisse tomber sa proie. Le Renard s'en saisit, et dit : « Mon bon "
        "Monsieur, apprenez que tout flatteur vit aux dépens de celui qui l'écoute : "
        "cette leçon vaut bien un fromage, sans doute. »"
    )
    ids = tok.encode(long_text)
    ratio = len(long_text) / len(ids)
    print(f"  Text length: {len(long_text)} chars → {len(ids)} tokens")
    print(f"  Compression: {ratio:.2f} chars/token")
    # A trained BPE on French should get at least 3 chars/token
    assert ratio > 2.5, f"Compression ratio too low: {ratio:.2f} (expected > 2.5)"
    print("[OK] Compression ratio acceptable")


if __name__ == "__main__":
    print("=" * 60)
    print("TOKENIZER TEST SUITE")
    print("=" * 60)
    tok = test_load()
    test_special_tokens(tok)
    test_encode_decode(tok)
    test_encode_fable(tok)
    test_no_unk(tok)
    test_compression_ratio(tok)
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
