import re
import emoji
def clean_text(tweet):
  """
  Cleans a tweet for use with CLIP by removing unnecessary noise while preserving context.
  :params: tweet = a single tweet text
  :return: cleaned tweet text
  """
  tweet = str(tweet)

  # Remove URLs
  tweet = re.sub(r"http\S+|www\S+|https\S+", "", tweet, flags=re.MULTILINE)

  # Remove user mentions (e.g., @username)
  tweet = re.sub(r"@\w+", "", tweet)

  # Convert emojis to text
  tweet = emoji.demojize(tweet, delimiters=(" ", " "))

  # Convert text to lowercase
  tweet = tweet.lower()

  # Decode common abbreviations
  tweet = decode_abbreviations(tweet)

  # Remove non-alphanumeric characters except for basic punctuation
  tweet = re.sub(r"[^a-zA-Z0-9\s.,!?;:]", "", tweet)

  # Optionally, remove stopwords if they are not relevant to the context
  # stop = set(stopwords.words('english'))
  # tweet = ' '.join([word for word in tweet.split() if word not in stop])

  return tweet

abbreviations = {
  "thx": "thanks",
  "pls": "please",
  "btw": "by the way",
  "plz": "please",
  "u": "you",
  "r": "are",
  "idk": "I don't know"
}

def decode_abbreviations(text):
  words = text.split()
  decoded_text = ' '.join([abbreviations.get(word, word) for word in words])
  return decoded_text
