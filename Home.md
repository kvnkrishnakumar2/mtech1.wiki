
[nlp.html](https://github.com/user-attachments/files/35539116/nlp.html)

[NLP_Theory (1).html](https://github.com/user-attachments/files/35531393/NLP_Theory.1.html)
[NLP_Theory.pdf](https://github.com/user-attachments/files/35531411/NLP_Theory.pdf)
[NLP Section B & C MQP & Sept 2026.pdf](https://github.com/user-attachments/files/35539161/NLP.Section.B.C.MQP.Sept.2026.pdf)



1. Introduction to Natural Language Processing
(NLP)
What is NLP?
Natural Language Processing (NLP) is a branch of Artificial Intelligence (AI) that deals with the
interaction between computers and human languages.
The main objective of NLP is to automate the reading, interpretation and understanding of
human languages, also known as natural language.
Why is NLP Important?
1. Human-Computer Interaction: NLP enables computers to understand and interact with
humans using natural languages.
2. Automation: It automates tasks such as reading, interpreting, translating and analysing text.
3. Unstructured Data Analysis: It helps analyse large amounts of unstructured text data and
extract useful information.
4. Improved Decision-Making: It identifies patterns and insights from textual data, helping
organisations make better decisions.
2. Need for NLP
1. Analysis of Unstructured Text Data: Text data is unstructured and cannot be directly used
in Machine Learning and Deep Learning models like numerical data. It requires
preprocessing before analysis.
2. Understanding Human Language: NLP helps machines understand the meaning and
context of human language. Text is sequential in nature, and changing the order of words
can change the meaning of a sentence.
Example:
Original: "The cat and the dog sat on the wall."
Changed: "The cat and the wall sat on the dog."
Changing the order of words changes the meaning of the sentence.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 1 of 81
3. Applications of NLP
1. Auto-suggest and Autocomplete: Suggests possible words or search queries while typing.
2. Autocorrect: Identifies spelling mistakes and suggests corrected words.
3. Automatic Email Filtering: Classifies emails into categories such as Primary, Social and
Promotions.
4. Language Translation: Translates text from one language to another, such as Google
Translate.
5. Optical Character Recognition (OCR): Converts printed, typed or handwritten text in
images into machine-readable text.
6. Voice Assistants: Understands spoken requests and responds using speech, such as Alexa
and Siri.
7. E-commerce Customer Analytics: Analyses customer reviews and behaviour to
recommend products and understand customer preferences.
8. Social Media Analysis: Analyses posts, comments and reviews to understand user interests
and identify potentially offensive or misleading content.
9. Customer Analytics: Analyses customer conversations, call-centre transcripts and online
reviews to improve customer relationships.
5. Common Text Pre-processing / Cleaning
Methods
Text pre-processing and cleaning methods are divided into three major categories:
1. Text Standardization/Normalization
2. Eliminate Unessential Items from Text
3. Text Extraction
5.1 Text Standardization/Normalization
Text standardization or normalization is the process of converting text data into a consistent and
standardized format.
It involves several techniques to ensure that text is uniform and can be processed, analysed and
understood more easily by machines and humans.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 2 of 81
A. Case Conversion / Lowercasing
Lowercasing converts all words into lowercase.
It ensures that repeated occurrences of the same word in different cases are treated as the
same word.
It avoids redundant information caused by different capitalization.
Example:
Before: NLP is useful for Text Processing.
After: nlp is useful for text processing.
Python Code:
text = "NLP is Useful for Text Processing"
text = text.lower()
print(text)
B. Spelling Correction
Spelling correction identifies and corrects incorrectly spelled words.
It helps maintain consistency in text data.
It is useful when processing text collected from social media, reviews and user-generated
content.
Example:
Before: I recieved the mesage.
After: I received the message.
C. Stemming
Stemming helps standardize text by extracting the base or stem of a given word.
It reduces different forms of words to a common stem.
Stemming algorithms are generally rule-based.
The word is analysed using a series of rules to determine how to remove its ending.
Example:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 3 of 81
Original Word Stem
Connecting Connect
Connected Connect
Playing Play
Played Play
Limitations of Stemming:
1. Stemming removes word endings by chopping characters, so it may not always produce a
meaningful dictionary word.
2. It may fail to identify irregular forms. For example, going and gone may become go , but
went will not.
3. Different words may incorrectly be reduced to the same stem. For example, university
and universe may become univers .
Types of Stemmers
Three commonly used stemming algorithms are:
1. Porter Stemmer: Uses a sequence of rules to remove suffixes and reduce words to their
stems.
2. Snowball Stemmer: An improved stemming algorithm that supports multiple languages.
3. Lancaster Stemmer: Uses a more aggressive set of rules and may produce shorter stems.
Comparison:
Word Lancaster Snowball Porter
Connecting Connect Connect Connect
Connected Connect Connect Connect
Generous Gen Generous Gener
Generously Gen Generous Gener
D. Parts of Speech (POS) Tagging
POS tagging is an NLP process of categorizing words in a sentence according to their
grammatical role.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 4 of 81
The category depends on the definition of the word and its context.
It helps understand the structure and syntax of a sentence.
POS properties can be used to extract information using language rules.
NLP libraries such as NLTK and spaCy support POS tagging.
Examples of POS Tags:
Part of Speech Tag Example
Singular Noun NN Cat
Plural Noun NNS Cats
Proper Noun NNP Garfield
Personal Pronoun PRP He
Base Verb VB Sleep
Gerund VBG Sleeping
Adjective JJ Bad
Comparative Adjective JJR Worse
Adverb RB Quickly
Determiner DT A, An, The
Preposition IN Over
Coordinating Conjunction CC And, But
POS Tagging Challenges:
1. Ambiguity: A word may have different grammatical roles depending on its context.
Example:
It is a quick read. – Read is a noun (NN).
I like to read. – Read is a verb (VB).
2. Different Tag Sets: Different language resources use different numbers of POS tags.
Brown Corpus: 87 tags.
British National Corpus: 61 tags.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 5 of 81
Penn Treebank: 45 tags.
Approaches to POS Tagging:
1. Learning from annotated corpora.
2. Using regular expressions.
3. Using context and grammatical structure.
4. Using n-gram approaches.
5. Mapping untagged words using embeddings.
6. Using Recurrent Neural Networks (RNNs).
E. Lemmatization
Lemmatization reduces inflected words to their canonical or dictionary form, known as a
lemma.
It follows the same broad idea as stemming by reducing word variations and redundancy.
Unlike stemming, lemmatization considers the context in which a word is used.
It uses dictionaries to identify the correct base form.
It is also known as a dictionary-based approach.
Lemmatization requires POS tagging and has higher computational requirements.
Example:
Original Word Lemma
Going Go
Gone Go
Better Good
Cars Car
Studies Study
Difference Between Stemming and Lemmatization
Stemming Lemmatization
Removes prefixes or suffixes using rules. Converts words to their dictionary
form.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 6 of 81
Usually rule-based. Dictionary-based approach.
Does not consider context in the same way as
lemmatization.
Considers the context and POS of a
word.
May produce meaningless stems. Produces meaningful dictionary
words.
Generally faster. Requires more computation.
5.2 Eliminate Unessential Items from Text
This category focuses on removing unnecessary elements that do not contribute useful
information to a particular NLP task.
A. Stopwords
Stopwords are commonly used intervening words in a language.
Examples include a , the , is , are , and , in , and of .
These words may carry less information for certain NLP tasks.
Removing stopwords helps concentrate on important keywords and reduces lowinformation content.
Example:
Before: The cat is sitting on the table.
After: cat sitting table
Note: Stopword removal depends on the NLP task. Some words, such as not , can be important
for sentiment analysis.
B. Accented Characters
Text may contain accented characters from different languages.
These characters can be converted into their corresponding standard forms when required.
This helps maintain consistency in text data.
Example:
Before: café, naïve, résumé
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 7 of 81
After: cafe, naive, resume
C. Spaces, Digits, Punctuations and URLs
These elements can be removed or standardized depending on the NLP task.
1. Spaces:
Removes unnecessary spaces from text.
Multiple spaces can be converted into a single space.
Example:
Before: Natural Language Processing
After: Natural Language Processing
2. Digits:
Removes numerical characters when they are not required for the task.
Example:
Before: I bought 5 books in 2024.
After: I bought books in.
3. Punctuation:
Removes unnecessary punctuation marks such as commas, full stops and special symbols.
Example:
Before: Hello!!! How are you?
After: Hello How are you
4. URLs:
Removes website links when they are not required for text analysis.
Example:
Before: Visit https://example.com for details.
After: Visit for details.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 8 of 81
5.3 Text Extraction
Text extraction is the process of collecting or extracting meaningful text from different
sources.
Text may be extracted from websites, HTML documents and other data sources.
Web scraping is one method used to collect text from websites.
Unnecessary HTML tags and formatting elements can be removed to obtain clean text.
The extracted text can then be used for further NLP operations.
6. Text Extraction and Web Scraping
6.1 What is Web Scraping?
Web scraping is the process of collecting structured web data automatically.
It is also called web data extraction.
It helps extract useful information from websites for further analysis and NLP applications.
Python Packages for Web Scraping
1. Beautiful Soup: Used to extract information from HTML and XML documents.
2. Scrapy: Mainly used for building web spiders and web crawlers.
3. XML: Used to represent and structure data.
4. Specific API Packages: Examples include NewsAPI and Tweepy.
6.2 Beautiful Soup
Beautiful Soup is a Python library used for extracting information from HTML and XML
documents.
It helps navigate, search and extract specific information from web pages.
Typical Web Scraping Approach Using Beautiful Soup
1. Extract HTML Content: Collect the HTML content of a web page.
2. Convert HTML into an Object: Parse the HTML content into a structured object using
Beautiful Soup.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 9 of 81
3. Prettify: The prettify() method displays the HTML/XML structure in a properly indented
format.
4. Extract Title: The title attribute helps extract the title of the web page.
5. Extract String: The string property helps retrieve text from a tag.
6. Find First Occurrence: Use find() to fetch the first matching HTML tag.
7. Find All Occurrences: Use find_all() to fetch all matching HTML tags.
8. Extract by Class: Information can also be extracted using a specific HTML class.
9. Arrange Information: Fetch and organize the extracted information for further processing.
Example Code
import requests
from bs4 import BeautifulSoup
url = "https://example.com"
response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser")
# Display formatted HTML
print(soup.prettify())
# Extract webpage title
print("Title:", soup.title.string)
# Extract first paragraph
print("First Paragraph:", soup.find("p").get_text())
# Extract all paragraphs
paragraphs = soup.find_all("p")
for p in paragraphs:
 print(p.get_text())
7. Named Entity Recognition (NER)
7.1 What is Named Entity Recognition?
Named Entity Recognition (NER) is the process of identifying and categorizing named entities in
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 10 of 81
a given text.
Examples of entity categories include:
Person names
Organizations
Locations
Money
Time and dates
Example
Sentence:
Carrie works at Microsoft in Bengaluru and earns 50000 rupees.
Possible entities:
Entity Category
Carrie Person
Microsoft Organization
Bengaluru Location
50000 rupees Money
7.2 Three Major Steps in NER
1. Text Reading: The NER system reads the given text.
2. Entity Identification: Named entities are identified from unstructured text.
3. Classification: The identified entities are classified into categories such as Person,
Organization, Location and Money.
7.3 Approaches to NER
1. Matching with Tagged Corpus:
Matches text with entities available in an already tagged corpus.
It is fast but cannot handle ambiguity effectively.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 11 of 81
2. Rule-Based Approach:
Uses predefined rules to identify entities.
Example: Identifying words starting with capital letters.
It may not always work, especially when different types of proper nouns have similar
patterns.
3. Recurrent Neural Network-Based Approach:
Learns entity patterns from an entity-tagged corpus.
Uses neural networks to identify and classify entities.
7.4 Challenges in NER
1. Different Entities Sharing the Same Name:
The same word may represent different entities.
Example: Manish Jindal represents a person, whereas Jindal Steel represents a
company.
2. Common Words That Are Also Names:
Some common words can also be part of a person's name.
Example: Curry can refer to food or a person's surname, as in Tyler Curry.
3. Ambiguity in Order, Abbreviation and Style:
Names may appear in different formats.
Example:
Manish Jindal / Jindal, Manish
Department of Electrical Engineering / Dept. of Electrical Engineering
De Marzo / DeMarzo
8. Dependency Parsing
Dependency Parsing is an NLP technique used to identify grammatical relationships between
words in a sentence.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 12 of 81
Importance of Dependency Parsing
1. Shows how words in a sentence relate to each other.
2. Helps understand the structure and syntax of a sentence.
3. Identifies relationships between words, such as subject, object and verb.
4. Supports further language understanding and information extraction.
Example:
Sentence: The boy eats an apple.
Boy – Subject
Eats – Main Verb
Apple – Object
9. Word Cloud
A Word Cloud is a visual representation of text data in which frequently occurring words are
displayed using different font sizes.
Importance of Word Cloud
1. Helps identify frequently occurring words.
2. Provides a quick visual summary of text data.
3. Larger words represent higher frequency.
4. Helps identify important keywords and common topics.
5. Useful for analysing customer reviews, feedback and social media posts.
Python Code
!pip install wordcloud
from wordcloud import WordCloud
import matplotlib.pyplot as plt
text = "NLP is useful. NLP helps computers understand language. NLP is important."
wordcloud = WordCloud(
 width=800,
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 13 of 81
10. Essential NLP Libraries
Two important Python libraries used in NLP are NLTK and spaCy.
10.1 NLTK (Natural Language Toolkit)
NLTK was developed in 2001 by Steven Bird and Edward Loper at the University of
Pennsylvania.
It was developed to make learning and experimenting with NLP easier.
It is widely used for educational and research purposes.
Many of its functionalities are primarily focused on English.
Common Tasks Supported by NLTK
1. Tokenization
2. Stemming
3. Stopword Removal
4. Part-of-Speech Tagging
5. Text Processing
10.2 spaCy
spaCy is an NLP library primarily designed for production environments.
It can handle large amounts of text data.
It is used for information extraction, Natural Language Understanding (NLU) and text preprocessing.
It provides pre-trained language models and pipelines that users can customize.
It supports multiple languages and is widely used in industry.
 height=400,
 background_color="white"
).generate(text)
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.show()
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 14 of 81
Common Tasks Supported by spaCy
1. Tokenization
2. Text Classification
3. Named Entity Recognition
4. Part-of-Speech Tagging
5. Information Extraction
6. Text Pre-processing
10.3 Difference Between NLTK and spaCy
NLTK spaCy
Suitable for research and educational purposes. Preferred for production and industry
applications.
Commonly used for learning and experimenting
with NLP.
Designed to process large-scale text
data efficiently.
Many functionalities are limited primarily to
English.
Provides pre-trained models and
pipelines for multiple languages.
Supports Natural Language Generation tasks
such as translation and chatbots.
Does not provide the same Natural
Language Generation support.
Requires more storage space but is less
memory-intensive.
Offers different package sizes and is
more memory-intensive.
Provides several tools for individual NLP tasks. Provides integrated NLP pipelines.
Conclusion
NLTK is more suitable for learning, research and experimenting with NLP concepts, whereas
spaCy is preferred for building production-ready NLP applications and processing large
amounts of text data.
1. Conceptual Text Processing Terminologies
1.1 Document
A document is a collection of words or sentences that represents a single unit of text.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 15 of 81
It can be an article, paragraph, email, review, news report or any other text.
In NLP, each document is treated as an individual text sample for processing and analysis.
Example:
"The movie was excellent and the acting was amazing."
The complete sentence can be considered one document.
1.2 Corpus
A corpus is a collection of documents used for NLP processing and analysis.
It is generally used to train and evaluate NLP models.
A corpus may contain thousands or millions of documents.
Example:
Document 1: "I love machine learning."
Document 2: "Natural Language Processing is interesting."
Document 3: "Deep learning is useful."
All three documents together form a corpus.
1.3 Vocabulary
Vocabulary refers to the collection of all unique words present in a corpus.
Repeated words are considered only once.
It is used to create numerical representations of text.
Example:
Documents:
"I love NLP."
"I love Machine Learning."
Vocabulary:
[I, love, NLP, Machine, Learning]
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 16 of 81
There are five unique words.
1.4 Out-of-Vocabulary (OOV) Words
Out-of-Vocabulary words are words that are not present in the vocabulary of a model.
They may occur because of new words, spelling mistakes, technical terms or unseen words.
Traditional vocabulary-based methods may not process these words effectively.
Example:
Training vocabulary: [cat, dog, apple, ball]
New word: elephant
Since elephant is not present in the vocabulary, it is an OOV word.
1.5 Word Sense Disambiguation (WSD)
Word Sense Disambiguation is the process of identifying the correct meaning of a word
based on its context.
A single word can have multiple meanings.
WSD helps NLP systems understand the intended meaning of a word in a sentence.
Example:
Sentence 1: "I deposited money in the bank."
Here, bank means a financial institution.
Sentence 2: "The children played near the river bank."
Here, bank means the land beside a river.
The surrounding words help identify the correct meaning.
1.6 Tokenization
Tokenization is the process of breaking a larger text into smaller units called tokens.
Tokens can be words, sentences, characters or subwords.
It is one of the basic steps in NLP because models process text in smaller units.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 17 of 81
Example:
Input: I love Natural Language Processing.
Word tokens:
["I", "love", "Natural", "Language", "Processing"]
Sentence tokenization:
["I love Natural Language Processing."]
Challenges in Tokenization
1. Special Characters: Deciding how to handle punctuation and non-alphanumeric
characters.
2. Apostrophes: Words such as don't and I'm require appropriate splitting.
3. Two-word Entities: Names such as New Delhi should be handled correctly.
4. Compound Words: Languages such as German and Sanskrit may contain compound
words.
5. Subword Tokenization: Some words need to be split into smaller meaningful units.
1.7 N-grams
An N-gram is a sequence of N consecutive words or tokens from a given text.
It captures local word relationships and some word-order information.
N-grams are useful in language modelling, text prediction and text classification.
Types of N-grams
1. Unigram (N = 1):
Considers one word at a time.
Example: I love NLP
Unigrams: I , love , NLP
2. Bigram (N = 2):
Considers two consecutive words.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 18 of 81
Bigrams: I love , love NLP
3. Trigram (N = 3):
Considers three consecutive words.
Trigram: I love NLP
1.8 Word Vectorization
Word vectorization is the process of converting text or words into numerical vectors.
Machine Learning algorithms work with numerical data rather than raw text.
Therefore, text must be converted into numbers before it can be given to a machine
learning model.
Different vectorization techniques represent words and documents in different ways.
Example:
Text: I love NLP
Numerical representation could be:
[0, 1, 2]
The actual numbers depend on the vectorization technique used.
1.9 Bag of Words (BoW)
Bag of Words is a basic text vectorization technique.
It represents a document based on the frequency of words in the vocabulary.
It ignores grammar and the order of words.
Each document is represented by counting the occurrence of vocabulary words.
Before applying BoW, it is recommended to standardize the corpus.
Example:
Document 1: I love NLP
Document 2: I love AI
Vocabulary: [I, love, NLP, AI]
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 19 of 81
Document I love NLP AI
Document 1 1 1 1 0
Document 2 1 1 0 1
Each row represents a document, and each column represents a vocabulary word.
2. Conversion of Text to Numeric
2.1 What is Text-to-Numeric Conversion?
Machine Learning algorithms understand numerical values rather than raw text.
Therefore, text must be converted into numerical representations before being supplied to a
Machine Learning model.
This process is known as text vectorization or text-to-numeric conversion.
It helps models process textual information and identify patterns.
Techniques Used for Text-to-Numeric Conversion
1. One-Hot Encoding
2. Bag of Words (BoW)
3. CountVectorizer
4. TF-IDF Vectorization
2.2 One-Hot Encoding
Definition
One-Hot Encoding is a technique that represents each unique word using a binary vector.
Each word is assigned a unique position in the vocabulary.
The position corresponding to the word is marked as 1.
All other positions are marked as 0.
It indicates whether a particular word is present or represented.
Example
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 20 of 81
Vocabulary:
[I, love, NLP]
One-hot representation:
Word I love NLP
I 1 0 0
love 0 1 0
NLP 0 0 1
The word love is represented as:
[0, 1, 0]
Advantages
1. Simple and easy to understand.
2. Easy to implement.
3. Provides a unique representation for each word.
Disadvantages
1. Creates sparse vectors containing mostly zeros.
2. Requires more memory when the vocabulary is large.
3. Does not capture semantic relationships between words.
4. Does not represent the context or meaning of words.
2.3 Bag of Words (BoW)
Definition
Bag of Words is a text vectorization technique that represents a document based on the
frequency of words appearing in it.
It creates a vocabulary containing all unique words.
Each document is represented by counting the occurrences of vocabulary words.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 21 of 81
It ignores grammar and word order.
It is a modified version of One-Hot Encoding because it stores word counts instead of only
indicating presence or absence.
Example
Document 1: I love NLP
Document 2: I love AI
Step 1: Create vocabulary.
[I, love, NLP, AI]
Step 2: Count the occurrence of each word.
Document I love NLP AI
Document 1 1 1 1 0
Document 2 1 1 0 1
Document 1 vector:
[1, 1, 1, 0]
Document 2 vector:
[1, 1, 0, 1]
Advantages
1. Simple and easy to implement.
2. Converts text into numerical form.
3. Works well for basic text classification tasks.
4. Word frequency can provide useful information.
Disadvantages
1. Ignores the order of words.
2. Does not understand the semantic meaning of words.
3. Produces sparse vectors.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 22 of 81
4. The vector size increases with vocabulary size.
5. Frequently occurring words may receive high importance even if they are not meaningful.
2.4 CountVectorizer
Definition
CountVectorizer is a text vectorization technique available in Scikit-learn that converts a
collection of text documents into a matrix of token counts.
It first identifies unique words from the corpus.
It creates a vocabulary.
It counts how many times each word occurs in each document.
It generates a numerical document-term matrix.
Example
Document 1: I love NLP
Document 2: I love AI
Vocabulary:
[ai, i, love, nlp]
Document-term matrix:
Document ai i love nlp
Document 1 0 1 1 1
Document 2 1 1 1 0
Python Code
from sklearn.feature_extraction.text import CountVectorizer
documents = [
 "I love NLP",
 "I love AI"
]
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 23 of 81
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(documents)
print("Vocabulary:", vectorizer.get_feature_names_out())
print("Document-Term Matrix:")
print(X.toarray())
Advantages
1. Simple and easy to use.
2. Converts text into numerical features.
3. Considers word frequency.
4. Useful for text classification and document analysis.
Disadvantages
1. Does not capture semantic meaning.
2. Ignores word order.
3. Produces sparse matrices.
4. Frequent words may dominate the representation.
5. Vocabulary size can become very large.
2.5 TF-IDF (Term Frequency–Inverse Document Frequency)
Definition
TF-IDF is a text vectorization technique that measures the importance of a word in a document
compared with the entire collection of documents.
Term Frequency (TF) measures how frequently a word occurs in a document.
Inverse Document Frequency (IDF) measures how rare or common a word is across all
documents.
Words that occur frequently in one document but rarely across the corpus receive higher
importance.
Common words appearing in many documents receive lower importance.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 24 of 81
Components of TF-IDF
1. Term Frequency (TF)
Measures how often a word occurs in a particular document.
Formula:
TF = Number of times a term occurs in a document / Total number of terms in the document
2. Inverse Document Frequency (IDF)
Measures how important or rare a word is across the entire document collection.
Formula:
IDF = log(Total number of documents / Number of documents containing the term)
3. TF-IDF Formula
TF-IDF = TF × IDF
Example
Consider three documents:
Document 1: I love NLP
Document 2: I love AI
Document 3: I love Machine Learning
The word love appears in all three documents.
Therefore, it has low IDF because it is common.
The word NLP appears only in Document 1.
Therefore, it has higher IDF because it is less common across the corpus.
Thus, TF-IDF gives more importance to words that are distinctive to a document.
Python Code
from sklearn.feature_extraction.text import TfidfVectorizer
documents = [
 "I love NLP",
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 25 of 81
 "I love AI",
 "I love Machine Learning"
]
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(documents)
print("Vocabulary:", vectorizer.get_feature_names_out())
print("TF-IDF Matrix:")
print(X.toarray())
Advantages
1. Reduces the importance of frequently occurring common words.
2. Gives higher importance to distinctive words.
3. Useful for document classification and information retrieval.
4. Helps identify important keywords in documents.
5. Usually provides more informative features than simple word counts.
Disadvantages
1. Does not understand the actual semantic meaning of words.
2. Ignores the sequence and order of words.
3. Produces sparse vectors.
4. Does not naturally handle unseen vocabulary words.
5. Requires vocabulary and document-frequency calculations.
2.6 Difference Between CountVectorizer and TF-IDF
CountVectorizer TF-IDF
Counts the frequency of words. Measures the importance of words.
Uses raw word counts. Uses TF and IDF values.
Common words may receive high
counts.
Common words across documents receive lower
importance.
Does not consider document
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 26 of 81
frequency. Considers document frequency.
Simple frequency-based
representation. Importance-based representation.
3. Word Embeddings
3.1 What are Word Embeddings?
Word embeddings are mathematical representations of words in a continuous vector space.
Semantically similar words are mapped to nearby points in the vector space.
They are learned using models, typically neural networks, trained on large text corpora.
Unlike One-Hot Encoding, word embeddings can capture semantic relationships between
words.
They represent words using dense numerical vectors.
Example:
Words such as:
King, Queen, Prince, Princess
may have similar vector representations because they are semantically related.
Words such as:
King and Banana
are likely to have less similar vector representations.
3.2 Techniques Used for Word Embeddings
1. Word2Vec
Continuous Bag of Words (CBOW)
Skip-Gram
2. GloVe (Global Vectors)
3. FastText
4. Pre-trained Word Embeddings
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 27 of 81
3.3 Word2Vec
Definition
Word2Vec is a group of related models used to generate word embeddings.
It was developed by Tomas Mikolov and his research team at Google in 2013.
It learns word representations by using the surrounding words in a sentence.
It relies on local context, meaning that the meaning learned for a word is influenced by its
neighbouring words.
It contains two major models: CBOW and Skip-Gram.
A. Continuous Bag of Words (CBOW)
Definition:
CBOW is a Word2Vec technique that predicts a target word using its surrounding context words.
It uses the sliding window concept.
The surrounding words are given as input.
The model predicts the middle or target word.
The process is repeated by sliding the window across the sentence.
The learned weights are used to generate word embeddings.
Example:
Sentence:
The cat sits on the mat
Assume a window containing three words.
Context words:
The, sits
Target word:
cat
The model uses the surrounding words to predict cat .
Working:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 28 of 81
1. Convert input words into one-hot representations.
2. Select context words using a sliding window.
3. Feed context words into the neural network.
4. Predict the target word.
5. Train the network repeatedly.
6. Use the learned weights to obtain word embeddings.
Advantages:
1. Faster training compared with Skip-Gram.
2. Works efficiently with large datasets.
3. Predicts a target word using surrounding context.
4. Requires comparatively less computation.
Disadvantages:
1. May not perform as effectively as Skip-Gram for rare words.
2. Combines context information, which may lose some individual word information.
3. Uses local context and does not capture the complete sentence sequence.
B. Skip-Gram Model
Definition:
Skip-Gram is a Word2Vec technique that predicts surrounding context words using a given
target word.
It takes the centre or target word as input.
It predicts the neighbouring words.
It uses a sliding window to generate training examples.
It learns word embeddings from the relationships between target words and their
surrounding context.
Example:
Sentence:
The cat sits on the mat
Target word:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 29 of 81
cat
Context words:
The, sits
The model uses cat to predict its surrounding words, such as The and sits .
Working:
1. Select a target word from the sentence.
2. Identify surrounding context words using a window.
3. Feed the target word into the neural network.
4. Predict the surrounding context words.
5. Repeat the process across the corpus.
6. Use the learned weights to generate word embeddings.
Advantages:
1. Performs effectively with smaller training datasets.
2. Represents uncommon and rare words more effectively than CBOW in many cases.
3. Learns relationships between target words and context words.
4. Useful for learning detailed word representations.
Disadvantages:
1. Slower training compared with CBOW.
2. Requires more computation.
3. Performance depends on window size and training data.
4. Uses local context rather than the complete sentence context.
Difference Between CBOW and Skip-Gram
CBOW Skip-Gram
Predicts the target word from context
words. Predicts context words from the target word.
Context words are inputs. Target word is input.
Target word is output. Context words are outputs.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 30 of 81
Generally faster to train. Generally slower to train.
Performs well with frequent words. Often performs better with rare words.
Suitable for larger datasets. Can perform effectively with smaller
datasets.
3.4 Skip-Gram with Negative Sampling (SGNS)
Negative Sampling is a technique used to make Skip-Gram training more efficient.
Instead of predicting all words in the vocabulary, the model learns to distinguish actual
context words from randomly selected negative words.
It reduces the computational cost of training.
It is slower than CBOW but can represent uncommon words effectively.
Important Hyperparameters
1. Window Size: Determines how many neighbouring words are considered as context.
2. Number of Negative Samples: Determines how many randomly selected words are used as
negative examples.
Window Size:
Smaller window sizes (approximately 2–15) tend to produce embeddings with higher
similarity between interchangeable words.
Larger window sizes (approximately 15–50 or more) tend to capture broader word
relatedness.
3.5 GloVe (Global Vectors)
Definition
GloVe stands for Global Vectors.
It is a word embedding technique developed by Stanford University researchers in 2014.
It generates word vectors by using global word co-occurrence information from the entire
corpus.
It creates a co-occurrence matrix and uses matrix factorization to generate word vectors.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 31 of 81
It captures semantic and syntactic relationships between words.
What is a Co-occurrence Matrix?
A co-occurrence matrix is a matrix that represents how frequently two words occur
together within a defined context.
Each row and column represents a unique word.
Each entry represents the number of times one word occurs with another word.
Example:
Consider:
Sentence 1: I love NLP
Sentence 2: I love AI
A simplified co-occurrence matrix records relationships between words such as I , love , NLP
and AI .
Words that frequently occur together receive higher co-occurrence counts.
Working of GloVe
1. Collect a large text corpus.
2. Create a word co-occurrence matrix.
3. Calculate word co-occurrence statistics.
4. Apply matrix factorization and optimization.
5. Generate dense word vectors.
Example
Words such as ice and steam may both occur with water .
However:
Ice is more strongly associated with solid .
Steam is more strongly associated with gas .
GloVe uses these global co-occurrence relationships to learn meaningful word representations.
Advantages
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 32 of 81
1. Uses global word co-occurrence information.
2. Captures semantic and syntactic relationships.
3. Produces dense and meaningful word vectors.
4. Useful for NLP tasks such as text classification and similarity analysis.
Disadvantages
1. Requires a large corpus to learn effective representations.
2. Building and processing the co-occurrence matrix can require significant memory.
3. Traditional GloVe embeddings provide one fixed vector per word.
4. Does not naturally handle unseen words.
3.6 FastText
Definition
FastText is an open-source word embedding and text classification library developed by
Facebook (Meta).
It was released in 2015.
It is an extension of the Word2Vec approach.
It represents words using character-level N-grams along with the word itself.
It can generate representations for unseen words by using their character subword
information.
Working of FastText
1. Take a word as input.
2. Break the word into character N-grams.
3. Generate vector representations for these character N-grams.
4. Combine or average the subword vectors with the word representation.
5. Generate the final word embedding.
Example
Consider the word:
equal
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 33 of 81
For character N-grams of length 3, including boundary markers, examples are:
<eq , equ , qua , ual , al>
FastText learns representations for these subword units and combines them to represent the
complete word.
Advantages
1. Handles Out-of-Vocabulary words more effectively.
2. Can handle spelling variations and uncommon words.
3. Captures subword information.
4. Useful for languages containing many word forms.
5. Can generate representations for previously unseen words using character N-grams.
Disadvantages
1. Requires more computation than basic Word2Vec because it processes subword
information.
2. Generates and stores additional character N-gram representations.
3. Training can be slower because of the additional subword calculations.
4. Subword similarity does not always guarantee semantic similarity.
3.7 Difference Between Word2Vec, GloVe and FastText
Word2Vec GloVe FastText
Uses local context
words.
Uses global co-occurrence
statistics.
Uses character-level
subwords and word
information.
Learns through
prediction.
Learns using a co-occurrence
matrix and optimization.
Learns representations using
character N-grams.
Includes CBOW and
Skip-Gram. Uses global word relationships. Extends the Word2Vec
approach.
Does not naturally
handle unseen words.
Does not naturally handle
unseen words.
Can generate representations
for unseen words.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 34 of 81
Learns word-level
representations.
Learns word-level
representations.
Learns subword-aware
representations.
3.8 Pre-trained Word Embeddings
Definition
Pre-trained word embeddings are word vectors that have already been trained on large text
datasets.
They may contain vectors for millions of words and phrases.
They are commonly trained using Word2Vec, GloVe or FastText.
These embeddings can be reused in other NLP models through Transfer Learning.
Advantages
1. Saves training time and computational resources.
2. Provides useful word representations learned from large datasets.
3. Helps models learn effectively even with limited task-specific training data.
4. Supports Transfer Learning.
5. Can improve model performance and generalization.
Examples
Google News Word2Vec embeddings.
Stanford GloVe embeddings.
FastText pre-trained embeddings.
SEQUENCE TO SEQUENCE (SEQ2SEQ)
LEARNING
1. Natural Language Processing (NLP)
NLP is a branch of Artificial Intelligence that enables computers to understand, interpret,
process and generate human language.
Examples:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 35 of 81
Sentiment analysis
Language translation
Chatbots
Text summarization
Speech recognition
2. Text Classification
Text classification is the process of categorizing text into one among a group of predefined
classes.
Example:
"The match was exciting" → Sports
"The government announced a new policy" → Politics
"Healthy food improves fitness" → Food
Two broad approaches:
1. Rule-based systems – Classify text using predefined linguistic rules and keywords.
2. Machine-based systems – Learn patterns from previously labelled datasets and predict
classes for new text.
3. Machine Translation
Machine Translation refers to an automated system that translates text from one human
language to another while considering grammar, syntax, semantics and context.
Example:
English: Hello
Spanish: Hola
Approaches to Machine Translation:
1. Rule-Based Machine Translation – Uses predefined grammatical, syntactic and semantic
rules.
2. Statistical Machine Translation – Uses statistical models learned from bilingual text.
3. Neural Machine Translation – Uses neural networks to understand context and generate
more accurate translations.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 36 of 81
4. Text Generation
Text Generation is the process of automatically generating meaningful text based on previously
provided words or context.
A text generation model learns the likelihood of the occurrence of words and predicts the next
word or sequence.
Examples:
Automatic sentence completion.
Next-word suggestions in emails.
Chatbot responses.
Text summarization.
5. Challenges in NLP
1. Contextual Words, Phrases and Homonyms
The same word can have different meanings depending on the sentence context.
Example: "Let's go near the pool" and "Let's play pool."
The word pool has different meanings in these sentences.
2. Irony and Sarcasm
People sometimes use words with meanings opposite to their literal definitions.
Example: Saying "What lovely weather!" during heavy rainfall.
3. Colloquialisms and Slang
Informal expressions and culture-specific language make NLP difficult.
Example: "Hard to swallow" means difficult to believe.
4. Domain-Specific Language
Different industries use specialized vocabulary.
Example: Healthcare terminology differs from legal terminology.
5. Syntax vs. Semantics
Syntax refers to the grammatical structure of a sentence.
Semantics refers to the actual meaning of a sentence.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 37 of 81
A sentence may be grammatically correct but semantically incorrect.
Example: "The elephant jumped over the wall to eat vada pav."
6. Syntax and Probability
A sentence may be grammatically correct but contain an unlikely word sequence.
NLP models must understand which word combinations are probable and meaningful.
6. Sequential Data
Sequential data is data in which the order of inputs matters.
The relationship between previous and current elements is important for understanding the
sequence.
Examples:
1. Speech
2. Text
3. Music
4. Protein and DNA sequences
5. Stock prices and time-series data
Example:
Consider these two sentences:
"Dog bites man."
"Man bites dog."
The words are the same, but their order changes the meaning.
7. Sequence-to-Sequence (Seq2Seq) Learning
Seq2Seq is a deep learning approach that converts an input sequence into an output sequence.
It is mainly used when both input and output are sequential data and their lengths may differ.
Examples:
English-to-Spanish translation.
Text summarization.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 38 of 81
Chatbot response generation.
Speech-to-text conversion.
Important points:
1. It processes sequential input data.
2. It learns relationships between words or elements.
3. It can generate output sequences of different lengths.
4. It commonly uses an Encoder–Decoder architecture.
5. RNN, GRU, LSTM and Bi-LSTM can be used in Seq2Seq architectures.
8. Encoder–Decoder Architecture
Encoder–Decoder is a neural network architecture commonly used in Seq2Seq learning.
It consists of two main components:
Encoder:
Takes the input sequence.
Processes the input and learns its important information.
Converts the input into a context representation.
Decoder:
Takes the context representation.
Generates the output sequence one element at a time.
Continues until the complete output is generated.
Example – Language Translation:
Input: "How are you?"
Encoder → Understands the input sentence and creates a context representation.
Decoder → Generates the translated sentence: "¿Cómo estás?"
9. Recurrent Neural Network (RNN)
RNN is a type of neural network designed to handle sequential data by modelling dependencies
between elements in a sequence.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 39 of 81
Unlike a traditional feedforward neural network, RNN uses loops to pass information from one
time step to the next.
Important terminologies:
Input (X): The word or data element provided at each time step.
Hidden State (h): Stores information learned from the current input and previous hidden
state.
Output (Y): The prediction generated at each time step.
Weights: Shared parameters used across different time steps.
Time Step: One processing stage in a sequence.
Example:
Input sentence: "I love machine learning."
RNN processes:
Time step 1 → I
Time step 2 → love
Time step 3 → machine
Time step 4 → learning
The hidden state carries information from one time step to the next.
10. Vanishing Gradient Problem
The vanishing gradient problem occurs when gradients become extremely small during
backpropagation through long sequences.
As a result, the network struggles to learn relationships between words that are far apart.
Example:
Consider a long sentence where the meaning of the final word depends on a word appearing
near the beginning.
A basic RNN may forget or fail to learn this long-term relationship.
Effects:
1. Difficulty learning long-term dependencies.
2. Earlier information may be lost.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 40 of 81
3. Slow or ineffective learning.
4. Poor performance on long sequences.
11. Exploding Gradient Problem
The exploding gradient problem occurs when gradients become excessively large during
backpropagation.
This causes large weight updates and unstable model training.
Effects:
1. Unstable learning.
2. Large changes in model weights.
3. Difficulty achieving convergence.
12. Long Short-Term Memory (LSTM)
LSTM is a special type of Recurrent Neural Network developed to overcome important
limitations of traditional RNNs.
It uses a gating mechanism to decide which information should be remembered, updated or
forgotten.
Important points:
1. Maintains long-term information using a Cell State.
2. Uses gates to control information flow.
3. Helps reduce the vanishing gradient problem.
4. Learns long-term dependencies more effectively than basic RNN.
5. Used in NLP tasks such as text generation and language translation.
13. Cell State
Cell State is the long-term memory of an LSTM network.
It carries important information across multiple time steps and allows the network to preserve
useful information for longer periods.
14. Hidden State
Hidden State represents the short-term memory of an LSTM.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 41 of 81
It carries information from the current time step and is used to produce the output.
Difference:
Cell State → Long-term memory.
Hidden State → Short-term memory.
15. Gates in LSTM
LSTM uses three main gates to control information flow.
1. Forget Gate
Decides what information should be removed from the previous cell state.
Uses the Sigmoid activation function.
Produces values between 0 and 1.
2. Input Gate
Decides what new information should be stored in the cell state.
Uses a Sigmoid layer to select information.
Uses a Tanh layer to create candidate values.
3. Output Gate
Decides what information should be produced as the output.
Uses the updated cell state to generate the hidden state.
16. Bidirectional LSTM (Bi-LSTM)
Bidirectional LSTM uses two LSTM networks to process the input sequence in two directions.
1. Forward LSTM processes the sequence from beginning to end.
2. Backward LSTM processes the sequence from end to beginning.
3. Outputs from both LSTMs are combined.
Example:
Sentence: "The movie was not good."
A forward LSTM processes words from "The" to "good".
A backward LSTM processes words from "good" to "The".
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 42 of 81
Combining both directions helps the model understand context from both sides.
17. Transformer Architecture
Transformer is a deep learning architecture introduced in 2017 to overcome important limitations
of sequential architectures such as RNN and LSTM.
Unlike RNN and LSTM, Transformers can process multiple tokens in parallel using attention
mechanisms.
Important points:
1. Supports parallel processing of input tokens.
2. Uses attention mechanisms to learn relationships between words.
3. Captures long-range dependencies more effectively.
4. Reduces dependence on sequential processing.
5. Forms the foundation of modern language models.
18. Long-Term Dependencies
Long-term dependencies refer to relationships between elements that are far apart in a
sequence.
Example:
"The book that I borrowed from the library last week was interesting."
To understand the sentence, the model must connect "book" with "was interesting", even
though several words appear between them.
LSTM and Transformers are designed to handle such relationships more effectively than basic
RNNs.
15. Gates in LSTM – Working and Mathematical Formulas
LSTM uses three main gates to control the flow of information.
Notation:
(x_t) = Current input
(h_{t-1}) = Previous hidden state
(C_{t-1}) = Previous cell state
(C_t) = Current cell state
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 43 of 81
(\sigma) = Sigmoid activation function
(\tanh) = Hyperbolic tangent activation function
(W) = Weight matrix
(b) = Bias
(\odot) = Element-wise multiplication
1. Forget Gate
Decides what information should be removed from the previous cell state.
Formula:
$$
f_t = \sigma(W_f[h_{t-1},x_t]+b_f)
$$
Sigmoid produces values between 0 and 1.
0 means completely forget.
1 means completely retain.
2. Input Gate
Decides what new information should be stored in the cell state.
Input Gate Formula:
$$
i_t = \sigma(W_i[h_{t-1},x_t]+b_i)
$$
Candidate Cell State Formula:
$$
\tilde{C}t = \tanh(W_C[h{t-1},x_t]+b_C)
$$
The Input Gate selects the information.
The Candidate Cell State generates new information to be added to memory.
3. Cell State Update
The cell state is updated by combining retained previous information and selected new
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 44 of 81
information.
Formula:
$$
C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t
$$
(f_t \odot C_{t-1}) represents retained information.
(i_t \odot \tilde{C}_t) represents new information added to memory.
4. Output Gate
Decides what information should be passed to the next hidden state.
Output Gate Formula:
$$
o_t = \sigma(W_o[h_{t-1},x_t]+b_o)
$$
Hidden State Formula:
$$
h_t = o_t \odot \tanh(C_t)
$$
Complete LSTM Working – In Sequence
1. Forget Gate decides what old information to remove.
2. Input Gate decides what new information to store.
3. Cell State is updated using old and new information.
4. Output Gate decides what information to produce.
5. Hidden State is passed to the next time step.
Remember the formula sequence for exams:
$$
f_t \rightarrow i_t \rightarrow \tilde{C}_t
\rightarrow C_t \rightarrow o_t \rightarrow h_t
$$
Important:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 45 of 81
Sigmoid activation produces values between 0 and 1.
Tanh activation produces values between -1 and +1.
1. What is Sequential Data?
Sequential data is data in which the order of inputs matters. The meaning or interpretation of
the data depends on the sequence in which the elements appear.
Examples:
1. Text – the order of words determines sentence meaning.
2. Speech – the order of sounds forms words and sentences.
3. Music – the order of notes creates a melody.
4. DNA and protein sequences – the order of elements carries biological information.
5. Stock prices – the order of values represents changes over time.
Example:
"Dog bites man"
"Man bites dog"
The same words are used, but changing their order changes the meaning.
2. Text Processing and Seq2Seq Model
Text data is sequential because the order of words plays an important role in understanding the
meaning of a sentence.
A Sequence-to-Sequence (Seq2Seq) model is a neural network architecture that converts an
input sequence into an output sequence.
It is commonly used in tasks such as:
Language translation
Text summarization
Chatbots
Speech recognition
Example – Machine Translation:
Input: "How are you?"
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 46 of 81
Output: "¿Cómo estás?"
The model receives a sequence of words in one language and generates a corresponding
sequence in another language.
3. Seq2Seq Model Architecture
A typical Seq2Seq model consists of two main components:
A. Encoder
The encoder receives the input sequence.
It processes the input and captures important information.
It converts the input sequence into a representation called the context representation.
This representation is passed to the decoder.
B. Decoder
The decoder receives the representation generated by the encoder.
It uses this information to generate the output sequence.
It generates output elements step by step until the complete output is produced.
Example: English to French Translation
Input: "I love NLP"
Encoder: Processes the English sentence and creates an internal representation.
Decoder: Uses that representation to generate the French translation.
Output: "J'aime le NLP"
Important: The encoder understands and represents the input sequence, while the decoder
generates the output sequence.
4. Seq2Seq Model Architectures
The lecture identifies the following architectures used in Seq2Seq models:
1. Recurrent Neural Network (RNN)
2. Gated Recurrent Unit (GRU)
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 47 of 81
3. Long Short-Term Memory (LSTM)
4. Bidirectional LSTM (Bi-LSTM)
These architectures are designed to process sequential information.
5. Recurrent Neural Network (RNN)
A Recurrent Neural Network (RNN) is a type of neural network designed to handle sequential
data by modelling dependencies between elements in a sequence.
Unlike a traditional feedforward neural network, an RNN uses a recurrent connection to pass
information from one time step to the next.
Key characteristics:
1. RNNs are designed for sequential data.
2. They process input elements one at a time.
3. They maintain a hidden state that carries information from previous time steps.
4. They use loops to pass information from one step to the next.
5. The same set of weights is shared across different time steps.
Example:
Input sentence: "I love Natural Language Processing"
The RNN processes the words sequentially:
Time Step 1: I
Time Step 2: love
Time Step 3: Natural
Time Step 4: Language
Time Step 5: Processing
At each time step, the network uses the current input and the previous hidden state to calculate
a new hidden state.
6. RNN Architecture – Important Components
1. Input (x): Represents the input element at the current time step. In NLP, it can represent a
word or its numerical vector.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 48 of 81
2. Hidden State (h): Stores information learned from the current and previous inputs. It acts
as the memory of the RNN.
3. Previous Hidden State (hₜ₋₁): Carries information from the previous time step.
4. Current Hidden State (hₜ): The updated memory generated using the current input and
previous hidden state.
5. Output (y): Represents the prediction or output generated by the network.
6. Weights: The same weight matrices are shared across all time steps.
7. Time Step: Represents one position or one input element in a sequence.
7. How Does an RNN Work?
An RNN processes a sequence step by step.
Working procedure:
1. The first input is provided to the RNN.
2. The input is combined with the initial hidden state.
3. The network applies weights and an activation function.
4. A new hidden state is generated.
5. The new hidden state is passed to the next time step.
6. The next input is processed along with the previous hidden state.
7. This process continues until all input elements are processed.
8. The network generates the required output.
RNN Hidden State Formula:
$$
h_t = \tanh(W_x x_t + W_h h_{t-1} + b)
$$
Where:
(h_t) = Current hidden state
(x_t) = Current input
(h_{t-1}) = Previous hidden state
(W_x) = Input weight matrix
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 49 of 81
(W_h) = Recurrent weight matrix
(b) = Bias
(\tanh) = Activation function
Simple Example:
Sentence: "I enjoy learning NLP"
The RNN first processes "I".
It stores information in its hidden state.
It processes "enjoy" using the previous hidden state.
It processes "learning" using the updated hidden state.
Finally, it processes "NLP".
Thus, information is carried from one word to the next.
8. RNN Cell Implementation – Virtual Vector Space
In a practical RNN implementation, each RNN cell can contain multiple hidden neurons rather
than just one neuron.
Important points:
1. The input may contain multiple elements, such as a vector containing three values.
2. The input passes through a layer of neurons.
3. The hidden state is represented as a vector containing multiple elements.
4. The previous hidden state is combined element-wise with the input representation.
5. The combined result passes through an activation layer.
6. Additional layers can process the information to generate the output and updated hidden
state.
7. The new hidden state is stored and passed to the next time step.
8. The input size, output size, and hidden-state size can be different.
Important: The input representation used in the hidden-state calculation must have a
compatible dimension with the hidden-state representation.
9. RNN Limitations
Although RNNs are useful for sequential data, they have several limitations.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 50 of 81
1. Vanishing Gradient Problem
During backpropagation, gradients may become extremely small.
Earlier time steps receive very small updates.
The network struggles to learn relationships between words that are far apart.
As a result, long-term dependencies are difficult to capture.
2. Exploding Gradient Problem
During backpropagation, gradients may become extremely large.
This can cause unstable weight updates.
Training becomes difficult and may fail to converge.
3. Short-Term Memory
RNNs tend to retain recent information more effectively.
They may struggle to remember information from much earlier time steps.
This affects their ability to understand long sequences.
4. Slow Computation
RNNs process input elements sequentially.
The next time step depends on the previous hidden state.
Therefore, all time steps cannot be processed independently in parallel.
Processing long sequences can be slow.
5. Difficulty Learning Long-Term Dependencies
Important words may be separated by many other words.
The RNN may lose information about earlier words.
This reduces its ability to understand relationships across long sentences or documents.
6. Inadequate Memory
The hidden state must carry information from previous time steps.
A single hidden-state representation may not preserve all important information from a long
sequence.
10. Applications of RNN
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 51 of 81
1. Language modelling
2. Text generation
3. Speech recognition
4. Machine translation
5. Time-series forecasting
6. Sequence classification
11. Summary – RNN
RNN is designed to process sequential data.
It processes inputs one time step at a time.
It uses a hidden state to carry information between time steps.
The same weights are shared across all time steps.
It suffers from vanishing gradient, exploding gradient, and short-term memory limitations.
These limitations motivated the development of improved architectures such as LSTM and
Bi-LSTM.

 TRANSFORMER ARCHITECTURE AND
ATTENTION MECHANISM
1. What is a Transformer?
Transformer is a deep learning architecture introduced in 2017 in the research paper
"Attention Is All You Need."
It was primarily designed to solve sequence-related NLP tasks such as machine translation.
It overcomes important limitations of RNN and LSTM, particularly their difficulty in learning
long-term dependencies.
Unlike RNNs, Transformers do not process words one after another. They use an Attention
Mechanism to understand relationships between words in a sequence.
Transformers can process multiple words simultaneously, allowing parallel processing.
Example:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 52 of 81
Sentence: "The animal didn't cross the road because it was tired."
A Transformer uses attention to understand that the word "it" refers to "animal" by examining
relationships between words in the sentence.
2. Limitations of RNN and LSTM – Need for Transformer
1. Sequential Processing: RNN processes one word at a time, making training slower.
2. Long-Term Dependencies: RNN may struggle to remember information from earlier words
in long sentences.
3. Vanishing Gradient: During training, gradients may become very small, making it difficult to
learn long-range relationships.
4. Limited Parallelization: Words are processed sequentially, so parallel computation is
difficult.
How Transformer solves these limitations:
Uses self-attention to connect words regardless of their distance.
Processes the sequence in parallel during training.
Captures long-range dependencies more effectively.
Uses multiple attention heads to learn different relationships between words.
3. Transformer Architecture
The original Transformer architecture consists of two main blocks:
1. Encoder
2. Decoder
A. Encoder
The encoder reads and understands the complete input sentence.
It converts input words into meaningful contextual representations.
Each encoder block contains:
i. Multi-Head Self-Attention
ii. Add & Normalization
iii. Feed-Forward Neural Network
iv. Add & Normalization
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 53 of 81
B. Decoder
The decoder generates the output sequence one token at a time.
It uses previously generated words and information from the encoder.
Each decoder block contains:
i. Masked Multi-Head Self-Attention
ii. Add & Normalization
iii. Encoder-Decoder Attention
iv. Add & Normalization
v. Feed-Forward Neural Network
vi. Add & Normalization
Example – Machine Translation:
Input: "I love India."
Encoder understands the input sentence.
Decoder generates the translated sentence:
Output: "J'aime l'Inde."
4. Important Components of Transformer
1. Input Embedding
Converts each input word or token into a numerical vector.
Neural networks cannot directly understand text, so words must be represented
numerically.
Each token receives an embedding vector.
Example:
"Cat" → [0.2, 0.5, 0.8, 0.1]
2. Positional Encoding
Transformer processes words simultaneously and does not naturally understand their order.
Positional encoding provides information about the position of each word in a sentence.
A positional vector is added to the word embedding.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 54 of 81
In the original Transformer, positional encodings are fixed and calculated using sine and
cosine functions.
Example:
Sentence 1: "Dog bites man."
Sentence 2: "Man bites dog."
The words are similar, but their positions change the meaning. Positional encoding helps the
Transformer understand word order.
3. Attention Mechanism
Attention allows a model to focus on important words while processing a particular word.
It calculates how strongly one word is related to other words in a sequence.
Important words receive higher attention weights.
It helps the model understand context and long-distance relationships.
Example:
Sentence: "The bank was crowded because people came to deposit money."
While understanding "bank", attention can assign importance to words such as "deposit" and
"money" to identify the financial meaning.
4. Feed-Forward Neural Network
Each encoder and decoder block contains a feed-forward neural network.
It processes the output of the attention layer.
It applies transformations to learn more meaningful representations.
It consists mainly of fully connected layers and an activation function.
5. Add & Normalization
Skip/Residual Connection: Adds the input of a sublayer to its output.
Layer Normalization: Normalizes the values to make training more stable.
These components help improve gradient flow and support effective training.
5. What is Attention Mechanism?
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 55 of 81
Attention is a technique that allows a neural network to focus on relevant parts of the input
sequence while generating an output.
Main idea: Not every word in a sentence is equally important. Attention helps the model identify
which words are more relevant to the current word or task.
Example:
Sentence: "The student studied hard because she wanted to pass."
To understand "she", the model should focus more on "student" than on unrelated words.
Attention assigns different weights to words based on their relevance.
Working of Attention Mechanism
1. The input words are converted into numerical embeddings.
2. The model generates three vectors for each word: Query, Key and Value.
3. Query is compared with Keys to calculate attention scores.
4. Softmax converts the scores into attention weights.
5. Attention weights are multiplied by the Value vectors.
6. The weighted values are combined to produce the final contextual representation.
6. Query, Key and Value (Q, K, V)
Attention uses three important vectors:
1. Query (Q):
Represents what the current word is looking for.
It is used to find relevant information from other words.
2. Key (K):
Represents what information each word offers.
Keys are compared with the Query to calculate relevance.
3. Value (V):
Contains the actual information that will be combined based on attention weights.
Simple Example:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 56 of 81
Imagine searching for a book in a library:
Query: What book am I looking for?
Key: Information written on each book's label.
Value: Actual content of the selected book.
The Query is compared with Keys, and relevant Values receive higher weights.
7. Self-Attention Mechanism
Self-attention is a type of attention mechanism in which each word in a sentence can focus
on other words in the same sentence.
It helps the model understand the relationship between words.
It captures contextual meaning, even when related words are far apart.
Each word generates Query, Key and Value vectors.
Example:
Sentence: "The animal crossed the road because it was tired."
When processing "it", self-attention can give greater importance to "animal".
This helps the model understand the relationship between the pronoun and its reference.
Steps in Self-Attention
1. Convert input embeddings into Query (Q), Key (K) and Value (V) matrices.
2. Calculate similarity between Query and Key using dot product.
3. Divide the scores by the square root of the key dimension.
4. Apply Softmax to convert scores into attention weights.
5. Multiply attention weights with the Value matrix.
6. Combine the weighted values to obtain contextual representations.
Scaled Dot-Product Attention Formula
$$
Attention(Q,K,V)=Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$
Where:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 57 of 81
Q = Query matrix
K = Key matrix
V = Value matrix
Kᵀ = Transpose of Key matrix
dₖ = Dimension of Key vectors
Softmax = Converts attention scores into probabilities.
Why divide by √dₖ?
When the dimension of Key vectors is large, dot-product scores can become very large.
Large scores can make Softmax produce extremely small gradients.
Scaling helps stabilize the attention calculation and training.
8. Multi-Head Attention
Multi-Head Attention uses multiple attention heads instead of a single attention mechanism.
Each head learns different relationships between words.
It allows the model to focus on different positions and representation subspaces
simultaneously.
The outputs from all heads are concatenated and passed through a final linear
transformation.
The original Transformer paper used 8 attention heads.
Example:
Sentence: "The boy ate an apple because he was hungry."
Different attention heads may learn different relationships:
Head 1: "he" → "boy" (pronoun relationship)
Head 2: "ate" → "apple" (action and object relationship)
Head 3: "hungry" → "ate" (contextual relationship)
Multi-Head Attention Formula
$$
MultiHead(Q,K,V)=Concat(head_1,head_2,\ldots,head_h)W^O
$$
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 58 of 81
Where:
h = Number of attention heads
head = Output of an individual attention head
Concat = Combines the outputs of all heads
Wᴼ = Final trainable weight matrix
Advantages:
1. Focuses on different words and relationships simultaneously.
2. Captures different types of contextual information.
3. Improves the representation of words.
4. Helps understand complex sentence structures.
9. Masked Multi-Head Attention
Masked attention is used in the decoder of the original Transformer.
It prevents the decoder from looking at future words while predicting the current word.
Future positions are masked before applying Softmax.
This ensures that the model generates output in the correct sequence.
Example:
Suppose the target sentence is:
"I love India."
While predicting "love", the decoder can see "I" but cannot see the future word "India".
This prevents the model from using information that should not yet be available.
10. Encoder-Decoder Attention (Cross-Attention)
Encoder-decoder attention connects the encoder and decoder.
The Query comes from the decoder.
The Key and Value come from the encoder output.
It allows the decoder to focus on relevant parts of the input sentence while generating each
output word.
Example:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 59 of 81
During translation, when the decoder generates a particular English word, it can focus on the
corresponding relevant words in the original French sentence.
11. Difference Between Self-Attention and Multi-Head Attention
Self-Attention Multi-Head Attention
Uses one attention operation. Uses multiple attention heads.
Learns relationships between words. Learns different relationships in parallel.
Uses one set of Query, Key and Value
projections.
Uses multiple sets of Query, Key and Value
projections.
Captures contextual information. Captures multiple types of contextual
information.
Has a single attention output. Combines outputs from multiple attention
heads.
12. Advantages of Transformer
1. Parallel Processing: Processes multiple input tokens simultaneously during training.
2. Long-Term Dependencies: Captures relationships between words even when they are far
apart.
3. Contextual Understanding: Understands words based on their surrounding context.
4. Multi-Head Attention: Learns different relationships between words.
5. Scalability: Can be trained on large datasets and scaled to large models.
6. Wide Applications: Used in translation, summarization, sentiment analysis, text generation
and question answering.
13. Limitations of Transformer
1. Requires large amounts of training data for many applications.
2. Attention computation can become expensive for long sequences.
3. Requires high computational resources and memory.
4. Can produce incorrect or misleading outputs.
5. Positional information must be added because the architecture does not naturally process
words in sequence order.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 60 of 81
14. Applications of Transformer
1. Machine Translation – translating text between languages.
2. Text Summarization – generating shorter versions of documents.
3. Sentiment Analysis – identifying positive, negative or neutral opinions.
4. Named Entity Recognition – identifying names, locations and organizations.
5. Question Answering – answering questions using text.
6. Text Generation – generating meaningful sentences and paragraphs.
15. Important Transformer-Based Models
Model Main Characteristics
BERT Encoder-based model; understands context from both directions.
GPT Decoder-based model; primarily designed for text generation.
DistilBERT Smaller and faster version of BERT.
RoBERTa Improved training approach based on BERT.
ALBERT Lightweight version of BERT using parameter-sharing techniques.
BART Encoder-decoder model used for text generation and summarization.
T5 Encoder-decoder model that treats NLP tasks as text-to-text problems.
 BERT ARCHITECTURE AND SENTIMENT
ANALYSIS
1. What is BERT?
BERT stands for Bidirectional Encoder Representations from Transformers.
It is a pretrained Transformer-based language model introduced by Google in 2018.
BERT uses the encoder part of the Transformer architecture.
It understands the context of a word by looking at both the left and right sides of the word.
It generates contextual word representations, meaning the same word can have different
representations depending on its sentence.
BERT is mainly used for NLP tasks that require understanding the complete input sentence.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 61 of 81
Example:
Sentence 1: "I deposited money in the bank."
Sentence 2: "I sat near the river bank."
The word "bank" has different meanings in these sentences.
BERT uses the surrounding words to understand the correct meaning.
2. Why is BERT Important?
Traditional word representations often assign the same representation to a word even when its
meaning changes according to context.
BERT improves contextual understanding.
Important features:
1. Bidirectional Learning: Understands words using both left and right context.
2. Contextual Embeddings: Generates representations based on the complete sentence
context.
3. Pretrained Model: Learns language patterns from large text datasets before being used for
a specific task.
4. Transfer Learning: A pretrained BERT model can be fine-tuned for different NLP tasks.
5. Transformer Encoder: Uses self-attention to learn relationships between words.
3. BERT Architecture
BERT is based on the Transformer Encoder architecture.
It contains multiple encoder layers stacked one after another.
Each encoder uses self-attention and feed-forward neural network layers.
Self-attention allows each token to consider other tokens in the input sequence.
BERT produces contextual representations for the input tokens.
Main Components
1. Input Embedding
Converts tokens into numerical vectors.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 62 of 81
These vectors represent the input tokens.
2. Positional Embedding
Provides information about the position of each token.
Helps the model understand the order of tokens.
3. Segment/Token Type Embedding
Identifies which input sentence a token belongs to.
Useful when BERT receives two sentences together.
4. Transformer Encoder
Processes the input using multiple self-attention and feed-forward layers.
Learns relationships between words.
Generates contextual representations.
5. Output Representation
Produces contextual embeddings for every input token.
The representation of the special [CLS] token is commonly used for sentence-level
classification tasks.
4. How BERT Understands Language – Pretraining
BERT is pretrained on large text datasets before being fine-tuned for a particular task.
An important pretraining objective used by BERT is Masked Language Modeling (MLM).
Masked Language Modeling (MLM)
Some words in the input sentence are masked.
BERT predicts the missing words using the surrounding context.
It learns relationships between words from both directions.
Example:
Original sentence:
"I love machine learning."
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 63 of 81
Masked sentence:
"I love [MASK] learning."
BERT predicts:
"machine"
This helps BERT learn contextual relationships between words.
Next Sentence Prediction (NSP):
In the original BERT pretraining approach, another objective was Next Sentence Prediction.
The model learns whether one sentence logically follows another sentence.
It helps the model learn relationships between sentence pairs.
5. Important BERT Input Tokens
BERT uses special tokens to structure its input.
Token Meaning
[CLS
]
Added at the beginning of the input; its final representation is commonly used for
classification.
[SEP
] Marks the end of a sentence or separates two sentences.
[MASK
] Replaces a word during Masked Language Modeling.
[PAD
] Used to make input sequences equal in length.
[UNK
] Represents a token that is not available in the vocabulary.
Example:
Input sentence:
"I love NLP."
BERT input:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 64 of 81
[CLS] I love NLP . [SEP]
6. What is Fine-Tuning in BERT?
Fine-tuning means adapting a pretrained BERT model to perform a specific NLP task.
Instead of training a model from the beginning, we use the knowledge already learned by
BERT.
A task-specific output layer is added.
The model is trained using labelled data for the required task.
Example: Sentiment Analysis
A pretrained BERT model is fine-tuned using reviews labelled as:
Positive
Negative
Neutral
After training, it can predict the sentiment of new reviews.
7. BERT-Based Sentiment Analysis Pipeline
Sentiment analysis is an NLP task that identifies the emotional opinion expressed in text.
It generally classifies text into categories such as:
Positive
Negative
Neutral
Step 1: Input Text
Collect the text that needs sentiment classification.
The input may be a customer review, feedback, tweet or product comment.
Example:
"I absolutely love this product. The quality is excellent."
Step 2: Tokenization
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 65 of 81
BERT tokenizer converts text into smaller units called tokens.
Tokens may be complete words, subwords or special tokens.
Each token is mapped to an integer ID.
Special tokens such as [CLS] and [SEP] are added.
Attention masks are used to distinguish actual tokens from padding tokens.
Example:
Input:
"I love this product."
Tokenized input:
[CLS] I love this product . [SEP]
The tokenizer converts these tokens into numerical token IDs.
Step 3: Generate Input Features
The tokenized input is converted into numerical features required by BERT.
Important inputs include:
1. Input IDs: Numerical IDs representing the tokens.
2. Attention Mask: Indicates which tokens should be attended to and which are padding.
3. Token Type IDs: Identify sentence segments when multiple sentences are provided.
These inputs are passed to the BERT model.
Step 4: Contextual Embeddings
BERT processes the input using Transformer encoder layers.
Self-attention identifies relationships between tokens.
Each token receives a contextual representation.
The representation of a word depends on the surrounding words.
The final representation of [CLS] is commonly used for sentence-level classification.
Example:
Sentence: "The movie was not good."
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 66 of 81
BERT considers the relationship between "not" and "good" to understand the negative meaning.
Step 5: Classification Layer
A classification layer is added on top of BERT.
It receives the final [CLS] representation.
A fully connected layer converts the representation into class scores.
A Softmax function can convert these scores into class probabilities.
For example:
Sentiment Probability
Positive 0.05
Negative 0.90
Neutral 0.05
Step 6: Prediction
The class with the highest probability is selected.
The model produces the final sentiment label.
Example:
Input: "I absolutely love this product. The quality is excellent."
Predicted sentiment: Positive
8. BERT Sentiment Analysis – Flow Diagram
Input Text
↓
BERT Tokenizer
↓
Token IDs + Attention Mask + Token Type IDs
↓
BERT Transformer Encoder
↓
Contextual Embeddings
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 67 of 81
↓
[CLS] Representation
↓
Classification Layer
↓
Softmax
↓
Predicted Sentiment: Positive / Negative / Neutral
9. Advantages of BERT
1. Bidirectional Context: Understands words using both left and right context.
2. Contextual Embeddings: Represents words according to their context.
3. Transfer Learning: Pretrained knowledge can be reused for multiple NLP tasks.
4. Better Language Understanding: Learns complex relationships between words.
5. Multiple Applications: Can be fine-tuned for sentiment analysis, NER, question answering
and text classification.
6. Reduced Training Effort: Fine-tuning a pretrained model is generally easier than training a
language model from scratch.
10. Limitations of BERT
1. Requires high computational resources.
2. Pretraining requires large datasets and significant training time.
3. Standard BERT has a maximum input sequence length, commonly 512 tokens.
4. Can inherit biases from its training data.
5. It is primarily designed for understanding text rather than generating long text sequences.
11. Applications of BERT
1. Sentiment Analysis: Identifying positive, negative and neutral opinions.
2. Named Entity Recognition: Identifying names of people, organizations and locations.
3. Question Answering: Finding answers from a given passage.
4. Text Classification: Categorizing documents into different classes.
5. Search Engines: Improving the understanding of search queries.
6. Spam Detection: Identifying unwanted or spam messages.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 68 of 81
12. Difference Between BERT and GPT
BERT GPT
Uses Transformer Encoder. Uses Transformer Decoder.
Bidirectional context. Primarily uses left-to-right context.
Focuses on understanding text. Focuses on generating text.
Uses Masked Language Modeling during
original pretraining. Uses causal language modeling.
Suitable for classification and NER. Suitable for text generation.
Commonly uses [CLS] representation for
classification.
Generates the next token based on
previous tokens.
Types of Transformer Models
Transformer models are classified into three main types based on their architecture:
1. Encoder-Only Models
2. Decoder-Only Models
3. Encoder–Decoder Models
1. Encoder-Only Models
Definition
Encoder-only models use only the encoder part of the Transformer architecture. They read the
complete input sequence and generate contextual representations of words.
They use bidirectional self-attention, meaning each word can attend to both previous and future
words in the input sequence.
Working
1. Input text is converted into tokens.
2. Tokens are converted into numerical embeddings.
3. Positional embeddings provide information about word positions.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 69 of 81
4. The encoder processes the entire input using bidirectional self-attention.
5. Contextual representations are generated for each token.
6. These representations are used for downstream NLP tasks.
Characteristics
Uses only the Transformer encoder.
Understands context from both left and right directions.
Suitable for understanding and analyzing text.
Commonly trained using Masked Language Modeling (MLM).
Does not primarily focus on generating new text token by token.
Applications
1. Sentiment Analysis.
2. Named Entity Recognition (NER).
3. Text Classification.
4. Question Answering.
5. Extractive Question Answering.
Examples
BERT
ALBERT
RoBERTa
DistilBERT
ELECTRA
Example: BERT can analyze the sentence "The movie was excellent" and classify its sentiment
as positive.
2. Decoder-Only Models
Definition
Decoder-only models use only the decoder part of the Transformer architecture. They are
primarily designed for text generation by predicting the next word or token based on previously
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 70 of 81
generated tokens.
They use causal or masked self-attention, which prevents a token from accessing future tokens.
Working
1. Input text is converted into tokens.
2. Tokens are converted into embeddings.
3. Positional information is added.
4. The decoder processes the tokens using masked self-attention.
5. The model predicts the probability of the next token.
6. The predicted token is added to the sequence.
7. The process continues until the required text is generated.
Characteristics
Uses only the Transformer decoder.
Uses causal or masked self-attention.
Can attend only to previous tokens and the current token.
Commonly trained using next-token prediction.
Mainly designed for autoregressive text generation.
Applications
1. Text Generation.
2. Chatbots and Conversational AI.
3. Story Generation.
4. Code Generation.
5. Text Completion.
Examples
GPT
GPT-2
GPT-3
CTRL
Transformer-XL
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 71 of 81
Example: Given the input "Artificial Intelligence is", a decoder-only model may generate
"changing the world".
3. Encoder–Decoder Models
Definition
Encoder–Decoder models use both the encoder and decoder parts of the Transformer
architecture.
The encoder understands and represents the input sequence, while the decoder uses that
representation to generate the output sequence.
They are particularly useful for sequence-to-sequence tasks.
Working
1. Input text is converted into tokens and embeddings.
2. The encoder processes the input using self-attention.
3. The encoder generates contextual representations.
4. The decoder receives previously generated output tokens.
5. The decoder uses masked self-attention to process the output sequence.
6. Encoder–Decoder attention allows the decoder to attend to the encoder's output.
7. The decoder generates the output sequence token by token.
Characteristics
Uses both encoder and decoder.
Encoder understands the input sequence.
Decoder generates the output sequence.
Uses encoder–decoder attention to connect input and output.
Suitable for sequence-to-sequence learning tasks.
Applications
1. Machine Translation.
2. Text Summarization.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 72 of 81
3. Text-to-Text Generation.
4. Paraphrasing.
5. Question Answering and other input-to-output generation tasks.
Examples
T5
BART
Original Transformer model
Example:
Input: "How are you?"
Output: "¿Cómo estás?"
The encoder understands the English sentence, and the decoder generates its Spanish
translation.
4. Comparison of Three Transformer Model
Types
Featur
e
Encoder-Only Decoder-Only Encoder–Decoder
Archit
ecture Only Encoder Only Decoder Both Encoder and Decoder
Main
Purpo
se
Understand text Generate text Convert input sequence into output
sequence
Attenti
on
Bidirectional
Self-Attention
Causal/Maske
d SelfAttention
Encoder Self-Attention, Decoder Masked
Self-Attention and Encoder–Decoder
Attention
Conte
xt
Previous and
future tokens
Previous and
current tokens
Encoder reads input; decoder generates
output using available context
Trainin Commonly
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 73 of 81
g
Object
ive
Masked
Language
Modeling
Commonly
Next-Token
Prediction
Often Sequence-to-Sequence objectives
Output
Contextual
representations
Generated
tokens Generated output sequence
Applic
ations
Classification,
NER
Chatbots, text
generation Translation, summarization
Examp
les
BERT, RoBERTa,
ALBERT
GPT, GPT-2,
GPT-3 T5, BART
5. Important Pretrained Transformer Models
Model Architecture Main Purpose
BERT Encoder-Only Text understanding and classification
ALBERT Encoder-Only Lightweight BERT-based language
understanding
DistilBERT Encoder-Only Faster and smaller BERT-based model
RoBERTa Encoder-Only Improved BERT-style language understanding
GPT Decoder-Only Text generation
GPT-2 Decoder-Only Autoregressive text generation
GPT-3 Decoder-Only Text generation and few-shot learning
T5
Encoder–
Decoder
Text-to-text tasks
BART
Encoder–
Decoder Text generation and summarization
Original
Transformer
Encoder–
Decoder
Machine translation
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 74 of 81
6. Hugging Face Transformers Library
Definition
Hugging Face Transformers is an open-source Python library that provides pretrained
Transformer models for NLP and other machine learning tasks.
It provides access to pretrained models such as BERT, GPT, T5 and BART.
Important Features
1. Provides access to thousands of pretrained models.
2. Supports text classification, translation, summarization and text generation.
3. Provides pretrained tokenizers and model architectures.
4. Supports fine-tuning models on custom datasets.
5. Makes it easier to use Transformer models without building the complete architecture from
scratch.
Hugging Face Pipeline()
The pipeline() function provides a simple way to perform NLP tasks using pretrained models.
It combines:
Preprocessing and tokenization.
Model prediction.
Post-processing of model outputs.
Example:
from transformers import pipeline
classifier = pipeline("sentiment-analysis")
result = classifier("I really enjoyed this movie!")
print(result)
Output (illustrative):
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 75 of 81
[{'label': 'POSITIVE', 'score': 0.999}]
Here:
sentiment-analysis specifies the NLP task.
pipeline() loads a suitable pretrained model and tokenizer by default.
The model predicts the sentiment.
The output contains the predicted label and confidence score.
7. Bias in Pretrained Models
Definition
Bias in pretrained models refers to unfair or unwanted patterns learned from the training data.
If the training data contains social, cultural or gender biases, the model may reproduce those
biases in its predictions or generated text.
Causes
1. Biased training datasets.
2. Imbalanced representation of different groups.
3. Historical and social stereotypes in text.
4. Lack of diversity in training data.
Ways to Reduce Bias
1. Use diverse and representative training datasets.
2. Identify and remove biased training examples where appropriate.
3. Evaluate model predictions across different demographic groups.
4. Apply bias detection and mitigation techniques.
5. Monitor model outputs after deployment.
8. Quick Exam Revision
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 76 of 81
Encoder-Only: Understands input text using bidirectional attention. Example: BERT.
Decoder-Only: Generates text using next-token prediction. Example: GPT.
Encoder–Decoder: Uses an encoder to understand input and a decoder to generate
output. Example: T5.
Hugging Face: Library containing pretrained Transformer models and tools.
Pipeline(): Simplifies NLP tasks by combining preprocessing, model prediction and postprocessing.
Bias: Unfair patterns learned from training data that can affect model outputs.
1. Bidirectional LSTM (Bi-LSTM)
Definition
Bidirectional Long Short-Term Memory (Bi-LSTM) is an extension of LSTM that processes
sequential data in both forward and backward directions.
A normal LSTM reads a sentence from left to right, whereas Bi-LSTM reads the sentence in both
directions to understand information from past and future contexts.
Architecture
Bi-LSTM consists of two LSTM networks:
1. Forward LSTM: Processes the input sequence from beginning to end.
2. Backward LSTM: Processes the input sequence from end to beginning.
3. Output Layer: Combines the outputs of both LSTMs to generate the final representation.
Working
Consider the sentence:
"The movie was not good."
Forward LSTM reads: The → movie → was → not → good.
Backward LSTM reads: good → not → was → movie → The.
Both networks capture contextual information from different directions.
Their hidden states are combined to produce the final output.
The combined hidden representation is:
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 77 of 81
$$
h_t = [\overrightarrow{h_t};\overleftarrow{h_t}]
$$
Here:
(\overrightarrow{h_t}) = Forward LSTM hidden state.
(\overleftarrow{h_t}) = Backward LSTM hidden state.
([;]) = Concatenation of both hidden states.
Advantages
1. Captures information from both past and future contexts.
2. Understands the context of words more effectively.
3. Improves performance in many NLP tasks.
4. Useful when the complete input sequence is available.
5. Helps in understanding ambiguous words based on surrounding words.
Limitations
1. Requires more computation than a normal LSTM.
2. Uses more memory because it contains two LSTM networks.
3. Not suitable for real-time tasks where future input is unavailable.
4. Training can be slower than a unidirectional LSTM.
Applications
Named Entity Recognition (NER).
Sentiment Analysis.
Part-of-Speech Tagging.
Text Classification.
Speech Recognition.
2. Gated Recurrent Unit (GRU)
Definition
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 78 of 81
Gated Recurrent Unit (GRU) is a type of Recurrent Neural Network (RNN) designed to solve the
vanishing gradient problem and capture long-term dependencies.
GRU is a simplified version of LSTM. It uses two gates to control the flow of information and
does not maintain a separate cell state.
Architecture
GRU consists of two main gates:
1. Update Gate
Determines how much information from the previous hidden state should be retained.
Controls how much new information should be added.
Helps preserve important information from previous time steps.
Formula:
$$
z_t = \sigma(W_z[h_{t-1},x_t]+b_z)
$$
2. Reset Gate
Determines how much previous information should be forgotten.
Controls how much past information is used to calculate new candidate information.
Formula:
$$
r_t = \sigma(W_r[h_{t-1},x_t]+b_r)
$$
Working of GRU
1. The input sequence is provided to the GRU network.
2. The update gate decides how much previous information should be retained.
3. The reset gate decides how much previous information should be ignored.
4. A candidate hidden state is calculated using the current input and selected previous
information.
5. The update gate combines the previous hidden state and candidate hidden state.
6. The final hidden state is passed to the next time step.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 79 of 81
Candidate hidden state:
$$
\tilde{h}t = \tanh(W_h[r_t \odot h{t-1},x_t]+b_h)
$$
Final hidden state:
$$
h_t = (1-z_t)\odot h_{t-1}+z_t\odot\tilde{h}_t
$$
Here:
(h_t) = Current hidden state.
(h_{t-1}) = Previous hidden state.
(x_t) = Current input.
(\sigma) = Sigmoid activation function.
(\tanh) = Hyperbolic tangent activation function.
(\odot) = Element-wise multiplication.
Advantages
1. Has a simpler architecture than LSTM.
2. Uses fewer gates and parameters.
3. Requires less memory.
4. Often trains faster than LSTM.
5. Helps capture long-term dependencies.
6. Reduces the vanishing gradient problem compared with a basic RNN.
Limitations
1. May perform less effectively than LSTM for some complex sequence tasks.
2. Does not have a separate cell state.
3. Performance depends on the dataset and application.
4. May not capture very complex long-term patterns as effectively in certain situations.
Applications
Text Classification.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM
Page 80 of 81
Sentiment Analysis.
Machine Translation.
Speech Recognition.
Time-Series Prediction.
Text Generation.
3. Important Exam Summary
Bi-LSTM: Processes the input sequence in both forward and backward directions to capture
past and future context.
GRU: A simplified LSTM architecture that uses update and reset gates to control information
flow without maintaining a separate cell state.
Key Difference:
Bi-LSTM uses two LSTM networks to process information in two directions.
GRU uses two gates to control information flow and simplify sequence learning.
https://code-format.com/ipynb-viewer 27/11/26, 6:47 AM


Jupyter Notebook Transcript
Kernel: Python 3 | Format: nbformat 4.0 | Sections B & C





import numpy as np import pandas as pd import re

import nltk

from nltk. corpus import stopwords

from nltk. stem import PorterStemmer, WordNetLemmatizer

from collections import Counter

from nltk. tokenize import RegexpTokenizer import gensim

from sklearn. feature_extraction. text import CountVectorizer, TfidfVectorizer

In [461] :



from tensorflow. keras. preprocessing. text import Tokenizer from keras. utils import to_categorical

from keras. preprocessing. sequence import pad_sequences from sklearn. preprocessing import LabelEncoder

from tensorflow. keras. models import Sequential

from tensorflow. keras. layers import Input, Embedding, SpatialDropout1D, LSTM, Dense

from tensorflow. keras. callbacks import EarlyStopping from sklearn. model_selection import train_test_split

from sklearn. metrics import accuracy_score, classification_report

In [462] :



# ! pip install gensim

In [463] :

Section B


2.a
Use the data.csv dataset as loaded in the notebook and clean the text feature as questioned below.

Replace any multiple spaces into single space. (Marks - 1 )

Remove all digits from text. (Marks - 1 )

Remove all punctuations from text. (Marks - 2)

Remove duplicate rows. (Marks - 1 )

Remove stopwords from the text feature. (Marks - 2)

Perform lemmetization stemming on text column. (Marks - 3)

Find out the 5 most frequent words in the text corpus. (Marks - 1 )

data = pd. read_csv( " data. csv") data. head( )

In [464] :



data. info( )

In [465] :



#cols = [" Text", " Score"]

#data = data[ cols] data. head( )

In [466] :



data. sentiment. value_counts( )

In [467] :



# Replace any multiple spaces into single space



def replace_multiple_spaces( text) :

return re. sub( r' \s+' , ' ' , str( text) ) . strip( )



data[" Cleaned_Text"] = data[" text"] . apply( replace_multiple_spaces)

data. head( )

In [468] :



# Remove all digits from text.



def remove_digits( text) :

return re. sub( r' [ 0- 9] ' , ' ' , text)



data[" Cleaned_Text"] = data[" Cleaned_Text"] . apply( remove_digits)

data. head( )

In [469] :



# Remove all punctuations from text.



def remove_punchtuations( text) :

return re. sub( r' [ ^\w\s] ' , ' ' , text)



data[" Cleaned_Text"] = data[" Cleaned_Text"] . apply( remove_punchtuations)

data. head( )

In [470] :

# Remove duplicate rows.



data. duplicated( ) . sum( )

In [471] :



data = data. drop_duplicates( ) data. duplicated( ) . sum( )

In [472] :



nltk. download( " stopwords")

In [473] :



# Remove stopwords from the text feature.

stop_words = set( stopwords. words( " english") )



def remove_stopwords( text) :

return ' ' . j oin( [ word for word in text. split( ) if word not in stop_words] )



data[" Cleaned_Text"] = data[" Cleaned_Text"] . apply( remove_stopwords)

data. head( )

In [474] :



# Perform stemming on text column.



ps = PorterStemmer( )



def stemming( text) :

return ' ' . j oin( [ ps. stem( word) for word in text. split( ) ] )



data[" Cleaned_Text"] = data[" Cleaned_Text"] . apply( stemming)

data. head( )

In [475] :



nltk. download( " wordnet")

In [476] :



In [477] :

# Perform Lemmetizing on text column lemmetizer = WordNetLemmatizer( )



def lemmetizing( text) :

return ' ' . j oin( [ lemmetizer. lemmatize( word) for word in text. split( ) ] )



data[" Cleaned_Text"] = data[" Cleaned_Text"] . apply( lemmetizing)

data. head( )



# Find out the 5 most frequent words in the text corpus



all_words = ' ' . j oin( data[' Cleaned_Text' ] ) . split( ) top_5 = Counter( all_words) . most_common( 5) print( top_5)

In [478] :



2.b
Vectorize the cleaned text using word2vec embedding as questioned below.

Tokenize. (Marks - 2)

Vectorize cleaned text by building a Skip-Gram Word2Vec model. (Marks - 5)

Vectorize cleaned text by building a CBOW Word2Vec model. (Marks - 5)

Use trained Skip-Gram Word2Vec model to fetch the top 5 most similar word for the word 'covid'. (Marks - 4)

Use the trained CBOW Word2Vec model to fetch the top 5 most similar word for the word 'covid'. (Marks - 5)



# Tokenize

tokenizer = RegexpTokenizer( r' \w+' )



token_list = [ tokenizer. tokenize( word) for word in data[" Cleaned_Text"] ] len( token_list)

In [479] :



# Vectorize cleaned text by building a Skip- Gram Word2Vec mode

sg_model = gensim. models. Word2Vec( sentences=token_list, min_count=2, sg=1,

negative=10, epochs=15)

vocab_count_sg = len( sg_model. wv. key_to_index) print( vocab_count_sg)

In [480] :

# Vectorize cleaned text by building a CBOW Word2Vec model.

cbow_model = gensim. models. Word2Vec( sentences=token_list, min_count=2, sg=0,

negative=10, epochs=15)

vocab_count_cbow = len( cbow_model. wv. key_to_index) print( vocab_count_cbow)

In [481] :



# Use trained Skip- Gram Word2Vec model to fetch the top 5 most similar word for the word ' covid'

word = " covid" topn = 5



sg_model. wv. most_similar( word, topn=topn)

In [482] :



# Use the trained CBOW Word2Vec model to fetch the top 5 most similar word for the

word ' covid' . word = " covid" topn = 5



cbow_model. wv. most_similar( word, topn=topn)

In [483] :

Section C


3.a
Convert Textual output into numerical using countvectorizer (marks 6)

Convert Textual output into numerical using TfidfVectorizer (marks 6)

(Display the shape of the resulting Countvector/TF-IDF matrix & Get the vocabulary of TF-IDF)



# Convert Textual output into numerical using countvectorizer count_vectorizer = CountVectorizer( )

count_vector = count_vectorizer. fit_transform( data[" Cleaned_Text"] ) count_features = count_vectorizer. get_feature_names_out( ) count_vector. shape, count_features[: 10]

In [484] :



# Convert Textual output into numerical using TfidfVectorizer tfidf_vectorizer = TfidfVectorizer( )

tfidf_vector = tfidf_vectorizer. fit_transform( data[" Cleaned_Text"] ) tfidf_features = tfidf_vectorizer. get_feature_names_out( ) tfidf_vector. shape, tfidf_features[: 10]

In [485] :

3.b
Build LSTM multiclass text classification model on the cleaned dataset using Keras libraries.



# 1. Tokenization

keras_tokenizer = Tokenizer( oov_token=' OOV' ) keras_tokenizer. fit_on_texts( data[" Cleaned_Text"] )

sequences = keras_tokenizer. texts_to_sequences( data[" Cleaned_Text"] )

In [486] :



# 2. Sequence Padding

vocab_size = len( keras_tokenizer. word_index) + 1 max_len = max( len( seq) for seq in sequences)

X_padded = pad_sequences( sequences, maxlen=max_len, padding=' pre' )



print( f" Vocabulary Size: {vocab_size}")

print( f" Maximum Sequence Length: {max_len}")

print( f" Padded Sequence Matrix Shape: {X_padded. shape}")

In [487] :



# 3. label Encoding

label_encoder = LabelEncoder( )

y_int = label_encoder. fit_transform( data[' sentiment' ] ) num_classes = len( label_encoder. classes_)

y_onehot = to_categorical( y_int, num_classes=num_classes)

In [488] :



# 4. test- train split

X_train, X_test, y_train, y_test = train_test_split( X_padded, y_onehot,

test_size=0. 2, random_state=42, stratify=y_int)



print( " Classes: ", list( label_encoder. classes_) )

print( f" X_train shape: {X_train. shape}, y_train shape: {y_train. shape}")

print( f" X_test shape: {X_test. shape}, y_test shape: {y_test. shape}")

In [489] :



In [490] :

# 5. Vectorization



embedding_dim = sg_model. wv. vector_size

embedding_matrix = np. zeros( ( vocab_size, embedding_dim) , dtype=' float32' )

matched_words = 0



for word, idx in keras_tokenizer. word_index. items( ) :

if word in sg_model. wv: embedding_matrix[ idx] = sg_model. wv[ word] matched_words += 1



print( f" Embedding Matrix Shape: {embedding_matrix. shape}")

print( f" Words matched in Skip- Gram vocabulary: {matched_words} /

{len( keras_tokenizer. word_index) }")



lstm_model. compile( loss=' categorical_crossentropy' , optimizer=' adam' , metrics=

[' accuracy' ] ) lstm_model. summary( )

# 6. LSTM



lstm_model = Sequential( [ Input( shape=( max_len, ) ) ,

Embedding( input_dim=vocab_size, output_dim=embedding_dim,

weights=[ embedding_matrix] , trainable=True) ,

SpatialDropout1D( 0. 3) ,

LSTM( 128, dropout=0. 2) ,

Dense( num_classes, activation=' softmax' ) ] )

In [491] :



# 7. Train the Model

history = lstm_model. fit( X_train, y_train, epochs=10, batch_size=64,

validation_data=( X_test, y_test) )

In [492] :



# 8. Evaluate Model

test_loss, test_accuracy = lstm_model. evaluate( X_test, y_test, verbose=0)

print( f" Test Loss: {test_loss: . 4f}")

print( f" Test Accuracy ( Keras evaluate) : {test_accuracy: . 4f}")

In [493] :



y_pred_probs = lstm_model. predict( X_test, verbose=0) y_pred_classes = np. argmax( y_pred_probs, axis=1) y_true_classes = np. argmax( y_test, axis=1)

In [494] :

print( f" Test Accuracy ( sklearn accuracy_score) : {accuracy_score( y_true_classes,

y_pred_classes) : . 4f}") print( "\nClassification Report: \n")

print( classification_report( y_true_classes, y_pred_classes,

target_names=label_encoder. classes_) )

In [495] :

end
