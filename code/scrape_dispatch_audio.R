################################
# SCRAPE POLICE DISPATCH AUDIO #
################################

# load packages
pacman::p_load(
  
  # general
  tidyverse,
  here,
  dotenv, # API keys
  
  # scraping
  rvest,
  httr,
  jsonlite,
  purrr,
  
  # dates
  lubridate
)

# Set Up ------------------------------------------------------------------------------------------------------------------

# loading broadcastify username and password
load_dot_env()
b_username <- Sys.getenv("BCFY_USER")
b_password <- Sys.getenv("BCFY_PASS")

# set output directory
out_dir <- here("data", "raw", "audio")
  
# Broadcastify Login ------------------------------------------------------------------------------------------------------

# log into Broadcastify to access audio archives
broadcastify <- session("https://www.broadcastify.com/login/")

# list forms on login page
forms <- html_form(broadcastify)

# find form that has boxes for username, password, and action
login_form <- keep(forms, ~ all(c("username", "password", "action") %in% names(.x$fields)))[[1]]

# entering my values (username and password) into the form
login <- html_form_set(login_form, username = b_username, password = b_password)
  
# send form with my login
broadcastify_session <- session_submit(broadcastify, login)

# Scraping function ------------------------------------------------------------------------------------------------------

# format date as "dd/mm/yyyy"
scrape_broadcastify <- function(feed_id, date) {
  
  # loop to scrape all audio files from a certain day
  for (d in date %>% as.list()) {
    
    # GETTING LIST OF RECORDINGS # 
    
    # create URL for archive to specific date 
    date_url <- modify_url("https://www.broadcastify.com/archives/api/archives.php",
                      query = list(feedId = feed_id, date = date))
    
    # open url using my broadcastify session and get response from API
    res <- GET(date_url, handle = broadcastify_session$handle)
    
    # tell script to stop if the request doesn't succeed
    stop_for_status(res)
    
    # convert JSON response to a df
    recordings <- res %>% 
      # extract body from response
      content(., as = "text", encoding = "UTF-8") %>% 
      
      # convert from JSON to df
      fromJSON() %>% 
      
      # select only list of archived recordings
      pluck("archives") %>% 
      as_tibble()
    
    # print how many recordings there are
    if (length(recordings) == 0 || nrow(recordings) == 0) {
      message("No recordings for ", date)
    } else {
    message(nrow(recordings), " recordings for ", date)
    
      # run download loop only if there are recordings for that date
      
      # DOWNLOAD RECORDINGS # 
      for (i in seq_len(nrow(recordings))) {
      
      # pull id for recording
      id    <- recordings$id[i]
      
      # turn start time of recording into R date-time format
      start_time <- recordings$startTs[i] %>% 
        as_datetime(tz = "America/New_York") %>% 
        format("%Y%m%d_%H%M")
      
      # build destination file path 
      destination  <- file.path(out_dir, sprintf("%s_%s_%s.mp3", feed_id, start_time, id))
      
      # skip file if already downloaded
      if (file.exists(destination) && file.size(destination) > 0) next
      
      # download recording
      audio_file <- paste0("https://www.broadcastify.com/archives/download/", id) %>%
        GET(handle = broadcastify_session$handle, 
            write_disk(destination, overwrite = TRUE), 
            progress())
      
      # TROUBLESHOOT IF DOWNLOAD DIDN'T WORK #
      
      # check if download worked
      ok <- status_code(audio_file) == 200 && # server answered OK
        grepl("audio|octet-stream", headers(audio_file)$`content-type`) # file format was audio as expected
      
      # if download didn't work, print error code and delete the download
      if (!ok) {
        warning("Didn't get audio for ", id, " (status ", status_code(audio_file), ", ",
                headers(audio_file)$`content-type`, ")")
        unlink(destination) # delete download
      }
      
      # pause for 5 seconds before attempting to download another 
      Sys.sleep(5)
    }
    }
  }
}

# Run function -----------------------------------------------------------------------------------------------------------

# Indianapolis, IN
scrape_broadcastify(feed_id = "32602", 
                    date = "02/12/2026")

# Sacramento, CA
scrape_broadcastify(feed_id = "5688", 
                    date = "11/18/2026")

# Toledo, OH
scrape_broadcastify(feed_id = "32252", 
                    date = "07/15/2026")

# multiple days at once
#scrape_broadcastify("32602", seq(as.Date("2026-11-25"), as.Date("2026-12-02"), by = "day"))