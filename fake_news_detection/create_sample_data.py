import pandas as pd

fake = [
    "Aliens landed in New York City last night, government confirms secret contact",
    "Eating chocolate cures cancer overnight, doctors shocked by discovery",
    "Bill Gates microchips everyone through COVID vaccines, insider leaks",
    "The earth is flat, NASA admits all space photos are CGI fabrications",
    "Drinking bleach kills coronavirus instantly, medical professionals agree",
    "5G towers spread coronavirus, scientists confirm dangerous link",
    "Queen Elizabeth is a lizard person, royal insider reveals truth",
    "Apple releases iPhone that charges itself using solar energy",
    "Martians live under the surface of the moon, declassified docs show",
    "Coca-Cola secret ingredient is human blood, factory worker blows whistle",
    "Biden secretly replaced by body double, White House insider reveals",
    "Moon landing was filmed in a Hollywood studio, astronaut admits",
    "Vaccines contain 5G microchips to track citizens, whistleblower claims",
    "Chocolate milk comes from brown cows, dairy industry confirms",
    "Obama plans to invade Texas with UN troops, militia leader warns",
    "Pineapple on pizza causes instant death, Italian scientists say",
    "Windows 12 will pay you $500 to install, Microsoft announces",
    "Apple AirTags cause brain cancer, class-action lawsuit filed",
    "Birds are not real, they are government surveillance drones",
    "Drinking cow urine cures COVID-19, health ministry approves",
]

real = [
    "Stock market closes higher on positive jobs report, analysts say",
    "NASA launches new Mars rover to search for signs of ancient life",
    "Federal Reserve raises interest rates by quarter point to curb inflation",
    "World Health Organization announces new malaria vaccine trial results",
    "Local council approves new bike lane project after community vote",
    "Scientists discover new species of deep-sea jellyfish in Pacific",
    "University study links regular exercise to improved mental health",
    "City council passes budget allocating funds to public schools",
    "International space station crew conducts successful spacewalk repair",
    "Climate report shows global temperatures rose last year, UN says",
    "Supreme Court hears arguments on student loan forgiveness case",
    "Central bank cuts benchmark rate to stimulate economic growth",
    "New coronavirus variant detected in multiple countries, WHO monitors",
    "Parliament passes new data privacy protection law",
    "Local food bank distributes holiday meals to families in need",
    "Firefighters contain wildfire after three days of work",
    "Tech company reports quarterly earnings above analyst expectations",
    "School district announces new STEM curriculum for fall semester",
    "Marathon runner breaks world record at international championship",
    "City installs new electric vehicle charging stations downtown",
]

rows = []
for t in fake:
    rows.append({"text": t, "label": "FAKE"})
for t in real:
    rows.append({"text": t, "label": "REAL"})

df = pd.DataFrame(rows)
df.to_csv("data/sample_news.csv", index=False)
print(f"Saved {len(df)} rows to data/sample_news.csv")
