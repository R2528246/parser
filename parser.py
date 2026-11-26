import nltk
import sys


TERMINALS = """
Adj -> "country" | "dreadful" | "enigmatical" | "little" | "moist" | "red"
Adv -> "down" | "here" | "never"
Conj -> "and" | "until"
Det -> "a" | "an" | "his" | "my" | "the"
N -> "armchair" | "companion" | "day" | "door" | "hand" | "he" | "himself"
N -> "holmes" | "home" | "i" | "mess" | "paint" | "palm" | "pipe" | "she"
N -> "smile" | "thursday" | "walk" | "we" | "word"
P -> "at" | "before" | "in" | "of" | "on" | "to"
V -> "arrived" | "came" | "chuckled" | "had" | "lit" | "said" | "sat"
V -> "smiled" | "tell" | "were"
"""


NONTERMINALS = """
S -> NP VP | S Conj S
NP -> N | Det Nominal | NP PP
Nominal -> N | Adj Nominal
VP -> V | V NP | V PP | V NP PP | Adv VP | VP Adv | VP PP
PP -> P NP
"""


grammar = nltk.CFG.fromstring(NONTERMINALS + TERMINALS)
parser = nltk.ChartParser(grammar)


def main():
    # If filename specified, read sentence from file
    if len(sys.argv) == 2:
        with open(sys.argv[1], encoding="utf-8") as f:
            s = f.read()
    else:
        s = input("Sentence: ")

    # Convert input into list of words
    words = preprocess(s)

    # Attempt to parse sentence
    try:
        trees = parser.parse(words)
        found_parse = False

        # Print each tree as it is generated to avoid storing all parses in memory
        for tree in trees:
            found_parse = True
            tree.pretty_print()
            print("Noun Phrase Chunks")
            for np in np_chunk(tree):
                print(" ".join(np.flatten()))

        if not found_parse:
            print("Could not parse sentence.")

    except ValueError as e:
        print(e)


def preprocess(sentence):
    """Convert a sentence to lowercase alphabetic word tokens."""
    words = nltk.word_tokenize(sentence.lower())
    return [word for word in words if any(character.isalpha() for character in word)]


def np_chunk(tree):
    """Return NP subtrees that do not contain another NP subtree."""
    chunks = []
    for subtree in tree.subtrees(lambda t: t.label() == "NP"):
        if not any(
            child.label() == "NP"
            for child in subtree.subtrees()
            if child is not subtree and isinstance(child, nltk.Tree)
        ):
            chunks.append(subtree)
    return chunks


if __name__ == "__main__":
    main()
