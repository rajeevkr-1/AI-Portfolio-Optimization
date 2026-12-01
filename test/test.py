from newspaper import Article
import nltk

nltk.download("punkt_tab")

def extract_article_content(url):

    article = Article(url)

    article.download()
    article.parse()
    article.nlp()

    return {
        "content": article.text,
        "summary": article.summary
    }
extract_article_content(url="https://www.google.com/finance/")