import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import textstat
import statsmodels.api as sm
import re  #Python's Regular Expression module

# read in data
data = pd.read_csv('/Users/lukavulicevic/Desktop/LabSessionOne.csv', low_memory=False)

data['text_length'] = data['Body Text'].astype(str).apply(len)
data['token_count'] = data['Body Text'].astype(str).apply(lambda x: len(x.split()))
data['word_count'] = data['Body Text'].astype(str).apply(lambda x: len(x.split()))
data['sentence_count'] = data['Body Text'].astype(str).apply(lambda x: x.count('.'))
data['avg_word_length'] = data['Body Text'].astype(str).apply(
    lambda x: sum(len(word) for word in x.split()) / len(x.split()) if len(x.split()) > 0 else 0
)

# Define a simple set of stop words (for demonstration purposes) Why may removing words be good, why may it be bad?
stop_words = {'the', 'and', 'is', 'in', 'to', 'it', 'of', 'by', 'Luka'}

def remove_stop_words(text):
    """
    Remove punctuation and stop words from text.
    - re.sub is used to remove punctuation.
    - A simple list comprehension removes words present in the stop_words set.
    """
    # Remove punctuation (keep letters, digits, and whitespace)
    text_clean = re.sub(r'[^\w\s]', '', text)
    words = text_clean.split()
    filtered_words = [word for word in words if word.lower() not in stop_words]
    return ' '.join(filtered_words)

# Create a new column with text that has stop words removed
data['Body_Text_no_stop'] = data['Body Text'].astype(str).apply(remove_stop_words)

# Example 1: Extract all numeric sequences (e.g., years, numbers) from the text
def extract_numbers(text):
    return re.findall(r'\d+', text)
data['numbers_extracted'] = data['Body Text'].astype(str).apply(extract_numbers)

# Example 2: Extract email addresses from the text (if any)
def extract_emails(text):
    return re.findall(r'\b[\w\.-]+@[\w\.-]+\.\w+\b', text)
data['emails_extracted'] = data['Body Text'].astype(str).apply(extract_emails)




# Get character frequency histogram (overall across all texts)
all_text = ' '.join(data['Body Text'].astype(str).tolist())
char_counts = Counter(all_text)

def sort_key(c):
    if c.islower():
        return (0, c)
    elif c.isupper():
        return (1, c)
    else:
        return (2, c)

sorted_chars = sorted(char_counts.keys(), key=sort_key)
plt.figure(figsize=(10, 6))
plt.bar(sorted_chars, [char_counts[c] for c in sorted_chars])
plt.xlabel('Character')
plt.ylabel('Frequency')
plt.title('Character Frequency Histogram')
plt.tight_layout()
plt.show()

# Analysis for complexity:
data['flesch_reading_ease'] = data['Body Text'].astype(str).apply(textstat.flesch_reading_ease)
# The above is a measure of how easy the text is to read (scale 0-100, with 100 being easiest).

data['flesch_kincaid_grade'] = data['Body Text'].astype(str).apply(textstat.flesch_kincaid_grade)
# The above estimates the U.S. school grade level required to understand the text.

data['smog_index'] = data['Body Text'].astype(str).apply(textstat.smog_index)
# The above is an estimate of years of education required to understand the text.

# Analysis between two variables:
def scatter_plot(data, x_column, y_column):
    x = data[x_column]
    y = data[y_column]
    valid = data[[x_column, y_column]].dropna()
    x = valid[x_column]
    y = valid[y_column]
    X = sm.add_constant(x)
    model = sm.OLS(y, X).fit()

    # Print regression results
    alpha, beta = model.params
    t_alpha, t_beta = model.tvalues
    r_squared = model.rsquared

    print(f"Intercept (alpha): {alpha:.4f}, t-stat: {t_alpha:.2f}")
    print(f"Slope (beta): {beta:.4f}, t-stat: {t_beta:.2f}")
    print(f"R-squared: {r_squared:.4f}")

    # Plot scatter and regression line
    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, alpha=0.7, label='Data')
    plt.plot(x, model.predict(X), color='red', label='OLS Fit')
    plt.xlabel(x_column)
    plt.ylabel(y_column)
    plt.title(f'Scatterplot of {y_column} vs {x_column}')
    plt.legend()
    plt.tight_layout()
    plt.show()

y_var = 'R_W'  # Variable of interest; return from t+1 to t+5; week after publication

scatter_plot(data, 'flesch_reading_ease', 'flesch_kincaid_grade')
# The above shows how related these measures are.

scatter_plot(data, 'avg_word_length', y_var)
scatter_plot(data, 'flesch_reading_ease', y_var)
scatter_plot(data, 'smog_index', y_var)
# The above show the relationship (or lack thereof) between future 1-month returns and text complexity.

scatter_plot(data, 't+0', y_var)
scatter_plot(data, 'bm', y_var)
scatter_plot(data, 'ME', y_var)
scatter_plot(data, 'share_turnover', y_var)
# The above are various controls typically used in event study settings. See Tetlock (2008) for more details.

reg_var = ['t+0', 'avg_word_length', 'flesch_reading_ease', 'smog_index', 'bm', 'ME', 'share_turnover']
x = data[reg_var]
y = data[y_var]
valid = data[[y_var] + reg_var].dropna()
x = valid[reg_var]
y = valid[y_var]
X = sm.add_constant(x)
model = sm.OLS(y, X).fit()
print(model.summary())

# The above shows how low-hanging fruit like text complexity and length are bad predictors of future returns.
# Typically, controls like BM, ME, and Shareturnover perform much better than these low hanging fruit.
# Does that mean text data is useless?
# NO!
# We need to extract content from the text!
# We could achieve this through positive and negative words. Tetlock et al. (2008)
# What are positive and negative words?
# Loughran-McDonald have made a dictionary indicating what is what...

csv_path = '/Users/lukavulicevic/Desktop/Loughran-McDonald_MasterDictionary_1993-2024.csv'
df = pd.read_csv(csv_path)

# Build a set of words that have a non-NA entry in the 'Negative' column
negative_words = {word for word, neg in zip(df['Word'], df['Negative']) if pd.notna(neg)}

# Build a set of words that have a non-NA entry in the 'Positive' column
positive_words = {word for word, pos in zip(df['Word'], df['Positive']) if pd.notna(pos)}


def count_sentiment(text):
    """
    Tokenize the text into words (ignoring punctuation and case) and count how many words
    are present in the positive and negative word sets.
    """
    # Convert text to lowercase and extract words using regex
    tokens = re.findall(r'\b\w+\b', text.lower())

    # Count words found in each sentiment set
    pos_count = sum(1 for token in tokens if token in positive_words)
    neg_count = sum(1 for token in tokens if token in negative_words)

    return pd.Series({'positive': pos_count, 'negative': neg_count})

data[['positive', 'negative']] = data['text'].apply(count_sentiment)
data['NEG'] = data.apply(lambda row: row['negative'] / row['positive'] if row['positive'] > 0 else 0, axis=1)

scatter_plot(data, 'positive', y_var)
scatter_plot(data, 'negative', y_var)
scatter_plot(data, 'NEG', y_var)

reg_var = ['NEG', 't+0', 'avg_word_length', 'flesch_reading_ease', 'smog_index', 'bm', 'ME', 'share_turnover']
x = data[reg_var]
y = data[y_var]
valid = data[[y_var] + reg_var].dropna()
x = valid[reg_var]
y = valid[y_var]
X = sm.add_constant(x)
model = sm.OLS(y, X).fit()
print(model.summary())

