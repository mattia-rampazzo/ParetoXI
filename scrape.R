# Install and load necessary libraries
install.packages("worldfootballR", repos = c("https://jaseziv.r-universe.dev", "https://cloud.r-project.org"))
library(worldfootballR)
library(dplyr)
library(tidyr)
library(purrr)

# setwd("")

# These match the FBRef tables for Big 5 Leagues
# stat_types <- c("standard", "shooting", "passing", "gca", "defense", "misc", "keepers", "keepers_adv")
stat_types <- c("standard", "shooting", "passing", "defense", "misc", "keepers", "keepers_adv")
# "standard", "shooting", "passing", "passing_types", "gca", "defense", "possession" "playing_time", "misc", "keeper", "keeper_adv"

print("Downloading FBRef data for Big 5 Leagues...")

# Download and merge all FBRef tables
# We use 'load_' functions to avoid rate limits and for maximum speed
fbref_data <- lapply(stat_types, function(stat) {
  message(paste("Fetching:", stat))
  load_fb_big5_advanced_season_stats(season_end_year = 2025, stat_type = stat, team_or_player = "player")
})



# Fetch Transfermarkt Market Values
print("Fetching Transfermarkt Market Values...")
# Note: Country names must be specifically listed for TM
countries <- c("England", "Spain", "Germany", "Italy", "France")
tm_values <- tm_player_market_values(country_name = countries, start_year = 2024)

head(tm_values)


write.csv(tm_values, file="tm_values.csv")
write.csv(master_fbref_clean, file="master_fbref.csv")


join_keys <- c("Player", "Squad", "Comp")

master_fbref <- fbref_data[[1]]

for (i in 2:length(fbref_data)) {
  df <- fbref_data[[i]]
  cols_to_drop <- c("Nation", "Age", "Born")
  cols_to_keep <- c(join_keys, setdiff(names(df), c(names(master_fbref), cols_to_drop)))
  df <- df[, cols_to_keep]
  master_fbref <- full_join(master_fbref, df, by = join_keys)
}


# Fetch Transfermarkt Market Values
print("Fetching Transfermarkt Market Values...")
countries <- c("England", "Spain", "Germany", "Italy", "France")
tm_values <- tm_player_market_values(country_name = countries, start_year = 2024)

# Deduplicate tm_values - keep most recent/highest value
tm_values_dedup <- tm_values %>%
  group_by(player_url) %>%
  slice_max(player_market_value_euro, n = 1, with_ties = FALSE) %>%
  ungroup()

# Get player mapping
player_map <- player_dictionary_mapping()

# Join with diagnostics
print(paste("Starting rows:", nrow(master_fbref)))

joined_data <- master_fbref %>%
  inner_join(player_map, by = c("Url" = "UrlFBref"))
print(paste("After FBref-map join:", nrow(joined_data)))

joined_data <- joined_data %>%
  inner_join(tm_values_dedup, by = c("UrlTmarkt" = "player_url"))
print(paste("After TM join:", nrow(joined_data)))


write.csv(joined_data, file="full_data.csv")


final_data <- joined_data %>%
  select(
    # Core Identity
    Player, Squad, Comp, Nation, Age, Born, Pos,
    
    # Constraints
    Min_Playing, player_market_value_euro,
    
    # Forward Stats
    npxG_Expected, SoT_percent_Standard, G_per_Sh_Standard,
    
    # Midfield Stats
    PrgP_Progression, Cmp_percent_Total, KP, Final_Third,
    
    # Defense Stats
    TklW_Tackles, Won_percent_Aerial, Int, Blocks_Blocks,
    
    # Goalkeeper Stats
    PSxG_per_SoT_Expected, Save_percent, Stp_percent_Crosses
  ) %>%
  filter(Min_Playing >= 450) %>%
  distinct(Player, .keep_all = TRUE)

# Save
write.csv(final_data, "data/final_data.csv", row.names = FALSE)
print("Success! Dataset 'final_data.csv' is ready")