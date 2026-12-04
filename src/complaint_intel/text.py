"""Text helpers shared by every notebook."""
import re

DATE = re.compile(r"XX/XX/(?:X{2,4}|\d{2,4})?")    # redacted dates: XX/XX/XXXX, XX/XX/2022, XX/XX/22
AMOUNT = re.compile(r"\{\$[^{}]*\}")               # dollar amounts, which the CFPB wraps in braces: {$1,500.00}
REDACTION = re.compile(r"X{2,}")                   # anything else the CFPB removed: XXXX, XX
TOKEN = re.compile(r"(?u)\b\w\w+\b")   # scikit-learn's default token pattern: runs of 2+ letters or digits

def clean(text: str) -> str:
    """The text a model reads: the CFPB's redaction marks turned into three placeholder words.

    Dates are replaced first, so the general XX rule can't chop a date into pieces; then amounts;
    then any remaining run of 2 or more capital X. There are no word boundaries on purpose, so a
    redaction glued to a word ("XXXXowed") is split off as "xxredact owed".
    """
    text = DATE.sub(" xxdate ", text)
    text = AMOUNT.sub(" xxamount ", text)
    text = REDACTION.sub(" xxredact ", text)
    return " ".join(text.split())

def tokenize(text: str) -> list[str]:
    """The words TF-IDF counted: lowercase, then every run of 2 or more letters or digits.

    Give it cleaned text (clean() first), as TF-IDF had. Single characters ("a", "I", "5") are dropped.
    """
    return TOKEN.findall(text.lower())