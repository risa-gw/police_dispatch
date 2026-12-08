# load libraries
pacman::p_load(

  # general 
  tidyverse,
  here,
  dotenv, # API keys
  kableExtra, # pretty tables

  # running LLM model
  rsample,
  ellmer
)

# loading API key
load_dot_env()

# set seed
set.seed(36)

# Prep data ------------------------------------------------------------------------------------------

# load annotated data
manifest_annotated <- here("data", "manifest_annotated.csv") %>% 
  read_csv() 

# clean text before it goes into the model
full_data <- manifest_annotated %>%
  mutate(
    text_clean = text %>%
      str_remove_all(regex("^\\[s\\d+ \\| [\\d.]+\\] ?", multiline = TRUE)) %>%  # drop every "[s12 | 345.6] "
      str_replace_all("\n{2,}", "\n") %>% # drop blank lines left by empty transmissions
      str_trim() # drop leading/trailing blank lines
  )

# create strata so train/test/validation all have positives from each city
full_data_strata <- full_data %>% 
  group_by(file) %>%
  mutate(strata = paste(feed, any(label))) %>%
  ungroup()

# split into training/test/validation
data_split <- group_initial_validation_split(
  full_data_strata,
  group = file, # all chunks from a recording stay together
  prop   = c(0.1, 0.4), # train 10%, validation 40%, test 50%
  strata = strata # balance of cities and positive cases across sets
)

# saving splits
train <- training(data_split)
val   <- validation(data_split)
test  <- testing(data_split)

# check the split
bind_rows(train = train, val = val, test = test, .id = "split") %>%
  count(split, feed, label)

# Model settings ------------------------------------------------------------------------------------------

# forcing output to be TRUE or FALSE
structured_outputs <- type_object(
  prediction = type_boolean(required = TRUE)
)

# set fallback value as FALSE
fallback_value <- FALSE

# load prompt
system_prompt <- here("code", "text_surveillance_prompt.md") %>% 
  read_file()

# selecting model and prompt
chat <- chat_google_gemini(
  model = "gemini-3.5-flash-lite",
  system_prompt = system_prompt
)

# Model/metrics function --------------------------------------------------------------------------

# create function to run model and output metrics
# options for set are train, val, test
text_classifier <- function(set) {

# save set as name 
set_name <- deparse(substitute(set))
  
# inputting data to categorize
llm_predictions <- parallel_chat_structured(
  chat,
  prompts = as.list(set$text_clean),
  type = structured_outputs,
  on_error = "return"
)
  
# transforming output into clean csv
output <- set %>%
  bind_cols(llm_predictions) %>%
  mutate(
    prediction = coalesce(prediction, fallback_value)
  ) 

# save output as csv 
write_csv(output, here("results", "text", paste0("text_surveillance_", set_name, "_predictions.csv")))

# compute metrics
metrics <- output %>%
  summarise(
    n_chunks = n(),

    true_pos = sum(prediction & label, na.rm = TRUE),
    false_pos = sum(prediction & !label, na.rm = TRUE),
    false_neg = sum(!prediction & label, na.rm = TRUE),
    true_neg = sum(!prediction & !label, na.rm = TRUE),

    precision = true_pos / (true_pos + false_pos),       
    recall    = true_pos / (true_pos + false_neg),          
    f1        = (2 * precision * recall) / (precision + recall)
  )

# save metrics
write_csv(metrics, here("results", "text", paste0("text_surveillance_", set_name, "_metrics.csv")))

# print metrics
metrics
}


# Run model/metrics --------------------------------------------------------------------------------

# run classifiers on training/validation, iteratively improving prompt
text_classifier(train)
text_classifier(val)

# run on test set to compute final metrics
text_classifier(test)

# save a pretty table
pacman::p_load(kableExtra)

# metrics overall and per feed for table
metrics_by_feed <- read_csv(here("results", "text", "text_surveillance_test_predictions.csv")) %>%
  bind_rows(mutate(., feed = 0)) %>%   # copy of every row as feed 0 = all feeds
  group_by(feed) %>%
  summarise(
    Chunks = n(),
    TP = sum(prediction & label),
    FP = sum(prediction & !label),
    FN = sum(!prediction & label),
    TN = sum(!prediction & !label)
  ) %>%
  mutate(
    Precision = TP / (TP + FP),
    Recall    = TP / (TP + FN),
    F1        = 2 * Precision * Recall / (Precision + Recall),
    feed = recode(feed, `0` = "All feeds", `5688` = "Sacramento, CA", `32252` = "Toledo, OH", `32602` = "Indianapolis, IN")
  )

# table
metrics_by_feed %>%
  kable(col.names = c("", names(.)[-1]), 
    digits = 2, 
    format.args = list(big.mark = ","), 
    align = "c") %>%
  kable_classic(full_width = FALSE, font_size = 25) %>%
  add_header_above(c(" " = 2, "Confusion Matrix" = 4, " " = 3)) %>%
  add_header_above(c("Text classifier: test set performance" = 9),
                   bold = TRUE, font_size = 32, line = FALSE) %>%
  row_spec(1, bold = TRUE, extra_css = "border-bottom: 2px solid black") %>%
  footnote("TP = true positive, FP = false positive, FN = false negative, TN = true negative") %>%
  save_kable(here("results", "text", "text_surveillance_test_metrics.png"))
