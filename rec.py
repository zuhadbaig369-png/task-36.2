import nltk
import pandas as pd
import matplotlib.pyplot as plt
from nltk.corpus import gutenberg 

nltk.download("gutenberg")
 
bo_fi = gutenberg.fileids()
 
print("Books available in the Gutenberg corpus:", bo_fi)
 
book_data = []
for file_name in bo_fi:
    w = gutenberg.words(file_name)
    t = (file_name.replace(".txt", "").replace("-", " ").title())
    to_w = len(w)
    u_w = len(set(word.lower()
            for word in w
            if word.isalpha()))
 
    book_data.append({"book": t, "total_words": to_w, "unique_words": u_w})
 
books_df = pd.DataFrame(book_data)
 
print("\nStructured Book Dataset:", books_df.head())
print("\nMissing Values:", books_df.isnull().sum())
 
books_df = books_df.drop_duplicates(subset="book")
books_df["vocabulary_ratio"] = (books_df["unique_words"] / books_df["total_words"])
 
print("\nBook Features:", books_df.head())
 
books_df = books_df.sort_values("total_words", ascending=False)
 
print("\nBooks Sorted by Length:", books_df)
 
selected_book = "Austen Emma"
selected_length = books_df.loc[books_df["book"] == selected_book, "total_words"].iloc[0]
books_df["length_difference"] = abs(books_df["total_words"] - selected_length)
recommendations = (books_df[books_df["book"] != selected_book].sort_values("length_difference").head(5))
 
print("\nBooks similar in length to", selected_book)
print(recommendations[["book", "total_words", "unique_words"]])

top_books = books_df.head(10)
 
plt.figure(figsize=(11, 6))
plt.bar(top_books["book"], top_books["total_words"])
plt.title("Word Count of Gutenberg Books")
plt.xlabel("Book")
plt.ylabel("Total Words")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()