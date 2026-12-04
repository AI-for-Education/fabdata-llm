APPLICATION_REQUEST_UNATHORIZED = "Invalid or missing api token"
APPLICATION_REQUEST_REQUESTLIMIT = "You have exceeded your agreed request limit"

LLM_EMPTY_QUESTION = "You cannot ask an empty question"
LLM_EMPTY_ANSWER = "No answer provided"
LLM_INAPPROPRIATE_QUESTION = "Your question was deemed as inappropriate"
LLM_INAPPROPRIATE_RESPONSE = "The response to your question was deemed as inappropriate"
LLM_QUESTION_TOO_LONG = "The question you have submitted is too long, please reduce it"

LLM_DEFAULT_MAX_TOKENS = 500

# attempts per request, shared by transport errors and retryable empty
# responses (see fdllm.errors)
LLM_DEFAULT_MAX_RETRIES = 8

# seconds between status polls when waiting on a provider batch job
LLM_BATCH_POLL_INTERVAL = 60

# retries for idempotent batch operations (status, results, cancel,
# file download, and tag-verified creates) — batch create itself is
# retried only when a tag lets us check whether the submit landed
LLM_BATCH_OP_ATTEMPTS = 3
LLM_BATCH_RETRY_WAIT = 1