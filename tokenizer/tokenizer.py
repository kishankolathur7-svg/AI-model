import json
from pathlib import Path


class CharacterTokenizer:

    def __init__(self):

        self.vocabulary = []

        self.char_to_id = {}

        self.id_to_char = {}

        self.vocab_size = 0

        self.unk_token = "<UNK>"


    def fit(self, text):

        # Extract unique characters
        self.vocabulary = sorted(set(text))

        # Add unknown token
        self.vocabulary.append(self.unk_token)

        # Create character-to-ID mapping
        self.char_to_id = {
            char: index
            for index, char in enumerate(self.vocabulary)
        }

        # Create ID-to-character mapping
        self.id_to_char = {
            index: char
            for index, char in enumerate(self.vocabulary)
        }

        self.vocab_size = len(self.vocabulary)


    def encode(self, text):

        unk_id = self.char_to_id[self.unk_token]

        return [
            self.char_to_id.get(char, unk_id)
            for char in text
        ]


    def decode(self, token_ids):

        return "".join(
            self.id_to_char.get(index, self.unk_token)
            for index in token_ids
        )


    def save(self, filepath):

        data = {
            "vocabulary": self.vocabulary,
            "unk_token": self.unk_token
        }

        with open(filepath, "w", encoding="utf-8") as file:

            json.dump(data, file, indent=4, ensure_ascii=False)

        print("Tokenizer saved successfully!")


    def load(self, filepath):

        with open(filepath, "r", encoding="utf-8") as file:

            data = json.load(file)

        self.vocabulary = data["vocabulary"]

        self.unk_token = data["unk_token"]

        self.char_to_id = {
            char: index
            for index, char in enumerate(self.vocabulary)
        }

        self.id_to_char = {
            index: char
            for index, char in enumerate(self.vocabulary)
        }

        self.vocab_size = len(self.vocabulary)

        print("Tokenizer loaded successfully!")


# Test the tokenizer
if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    DATASET_PATH = PROJECT_ROOT / "data" / "dataset.txt"

    VOCAB_PATH = PROJECT_ROOT / "tokenizer" / "vocab.json"

    # Read dataset
    text = DATASET_PATH.read_text(encoding="utf-8")

    # Create tokenizer
    tokenizer = CharacterTokenizer()

    # Build vocabulary
    tokenizer.fit(text)

    print("Tokenizer created successfully!")

    print("\nVocabulary size:", tokenizer.vocab_size)

    print("Vocabulary:", tokenizer.vocabulary)

    # Test encoding
    sample = "Python"

    encoded = tokenizer.encode(sample)

    decoded = tokenizer.decode(encoded)

    print("\nOriginal text:", sample)

    print("Encoded text:", encoded)

    print("Decoded text:", decoded)

    assert sample == decoded

    print("Encoding and decoding verified!")

    # Test unknown characters
    unknown_sample = "Python!"

    unknown_encoded = tokenizer.encode(unknown_sample)

    unknown_decoded = tokenizer.decode(unknown_encoded)

    print("\nUnknown character test:")

    print("Original:", unknown_sample)

    print("Encoded:", unknown_encoded)

    print("Decoded:", unknown_decoded)

    # Save tokenizer
    print()

    tokenizer.save(VOCAB_PATH)

    # Create a new tokenizer
    loaded_tokenizer = CharacterTokenizer()

    # Load saved vocabulary
    loaded_tokenizer.load(VOCAB_PATH)

    loaded_encoded = loaded_tokenizer.encode(sample)

    print("\nLoaded tokenizer output:", loaded_encoded)

    print("Do both encodings match?", encoded == loaded_encoded)

    assert encoded == loaded_encoded

    assert tokenizer.vocabulary == loaded_tokenizer.vocabulary

    assert tokenizer.decode(tokenizer.encode(text)) == text

    assert unknown_encoded[-1] == tokenizer.char_to_id["<UNK>"]

    print("\nAll tokenizer tests passed!")

    print("Day 12 completed successfully!")