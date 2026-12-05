from datasets import load_dataset

ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
with open("wikitext2_train.txt", "w", encoding="utf-8") as f:
    f.write("".join(ds["text"]))   # each line already ends with "\n"
