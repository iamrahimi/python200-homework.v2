import time


# --- ML vs. LLM in Pipelines ---

# Q1
# The ML classifier uses the weather features to produce a consistent, trained
# binary prediction: good for running or skip. The LLM uses that prediction and
# the weather context to write a human-readable recommendation. The classifier
# is suited to a fixed prediction because it learned from labeled examples;
# the LLM is suited to explaining the result in natural language. If we swapped
# them, the LLM's binary answers could be less consistent, while the ML model
# could not write a useful recommendation because it only produces its trained
# output rather than freeform text.

# Q2
# - Converting "2023-07-04" to a day of the week: Use deterministic code because
#   date arithmetic has an exact, predictable answer.
# - Classifying a job posting as entry-level, mid-level, or senior: Use an LLM
#   to interpret the role and experience requirements in freeform text.
# - Predicting customer churn from 15 numeric features and labeled examples:
#   Use a trained ML model because there is structured data and known outcomes.
# - Normalizing "NYC", "New York City", and "New York, NY": Use deterministic
#   code with a mapping table so the same inputs always get the same canonical
#   value.
# - Summing revenue figures: Use deterministic code because arithmetic is exact
#   and does not need a learned model or language generation.

# Q3
# Incremental processing handles only new or changed records instead of
# repeating work on the entire dataset. It matters because the pipeline can
# avoid unnecessary model and LLM calls while keeping outputs current. If the
# transform reprocessed all 365 records each run, it could increase API and
# compute costs and overwrite existing results; if processing is not
# idempotent, it could also create duplicate or inconsistent output rows.


# --- Prompt Design ---

# Prompt Q1
# Alternative system prompt:
# "You are a weather recommendation assistant. Respond in exactly two sentences.
# In the first sentence, clearly state the prediction: good for running or skip.
# In the second sentence, briefly explain the main weather factors behind the
# prediction. Use only the information provided."
# The validation logic should accept exactly two complete sentences instead of
# one, and can check that the first sentence states the prediction and the
# second gives a reason. It should reject extra sentences or empty responses.

# Prompt Q2
# In production, use retries for temporary failures such as network timeouts,
# rate limits, or brief service errors. Retrying can let the pipeline recover
# without restarting the whole job; persistent failures should be logged and
# handled by the pipeline's error process.
def call_with_retry(client, messages, max_retries=3):
    """Call the chat completion API, retrying after exceptions.

    max_retries is the number of retries after the initial attempt.
    Returns the API response on success, or None after all attempts fail.
    """
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
            )
        except Exception:
            if attempt == max_retries:
                return None
            time.sleep(2)
