CITY_STATE = {
    "Albany": "NY", "Albuquerque": "NM", "Allentown": "PA", "Amarillo": "TX", "Atlanta": "GA",
    "Austin": "TX", "Bakersfield": "CA", "Baltimore": "MD", "Baton Rouge": "LA", "Birmingham": "AL",
    "Boston": "MA", "Buffalo": "NY", "Charleston": "SC", "Charlotte": "NC", "Chattanooga": "TN",
    "Chicago": "IL", "Cincinnati": "OH", "Columbia": "SC", "Corpus Christi": "TX", "Dallas": "TX",
    "Dayton": "OH", "Detroit": "MI", "El Paso": "TX", "Fort Wayne": "IN", "Fresno": "CA",
    "Grand Rapids": "MI", "Green Bay": "WI", "Greensboro": "NC", "Harrisburg": "PA", "Hartford": "CT",
    "Houston": "TX", "Indianapolis": "IN", "Jackson": "MS", "Jacksonville": "FL", "Kansas City": "MO",
    "Knoxville": "TN", "Laredo": "TX", "Las Vegas": "NV", "Lexington": "KY", "Little Rock": "AR",
    "Los Angeles": "CA", "Louisville": "KY", "Lubbock": "TX", "Madison": "WI", "Memphis": "TN",
    "Milwaukee": "WI", "Mobile": "AL", "Montgomery": "AL", "Nashville": "TN", "New Orleans": "LA",
    "New York": "NY", "Norfolk": "VA", "Oklahoma City": "OK", "Philadelphia": "PA", "Phoenix": "AZ",
    "Providence": "RI", "Raleigh": "NC", "Reno": "NV", "Richmond": "VA", "Salt Lake City": "UT",
    "San Antonio": "TX", "San Diego": "CA", "San Francisco": "CA", "Savannah": "GA", "Shreveport": "LA",
    "St. Louis": "MO", "Syracuse": "NY", "Tampa": "FL", "Toledo": "OH", "Tucson": "AZ",
    "Tulsa": "OK", "Washington": "DC",
}

STATE_DIVISION = {
    "CT": "New England", "MA": "New England", "RI": "New England",
    "NY": "Middle Atlantic", "PA": "Middle Atlantic",
    "IL": "East North Central", "IN": "East North Central", "MI": "East North Central",
    "OH": "East North Central", "WI": "East North Central",
    "MO": "West North Central",
    "DC": "South Atlantic", "FL": "South Atlantic", "GA": "South Atlantic", "MD": "South Atlantic",
    "NC": "South Atlantic", "SC": "South Atlantic", "VA": "South Atlantic",
    "AL": "East South Central", "KY": "East South Central", "MS": "East South Central",
    "TN": "East South Central",
    "AR": "West South Central", "LA": "West South Central", "OK": "West South Central",
    "TX": "West South Central",
    "AZ": "Mountain", "NM": "Mountain", "NV": "Mountain", "UT": "Mountain",
    "CA": "Pacific",
}


def state_of(city: str) -> str:
    return CITY_STATE.get(city, "UNKNOWN")


def division_of(city: str) -> str:
    return STATE_DIVISION.get(state_of(city), "UNKNOWN")
