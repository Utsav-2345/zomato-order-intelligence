from app.retrieval import PolicyIndex, split_text


def main():
    index = PolicyIndex(build=True)
    max_text = max(map(len, index.documents.values()))
    max_indexed = max(map(len, index.indexed))
    assert all(len(split_text(text, 300)) == 1 for text in [*index.documents.values(), *index.indexed])
    print(f"Chroma policies {index.collection.count()}, {index.dimension} dimensions, "
          f"max text {max_text}, max indexed {max_indexed}.")
    print("Metadata category RF:", index.dense("refund for cancelled order", limit=3, category="RF"))


if __name__ == "__main__":
    main()
