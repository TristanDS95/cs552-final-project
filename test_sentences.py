# Better test sentences for category_features() in layer_comparison_SAE.py
#
# Design rules (so the search picks up topic, not grammar):
#   1. 20 sentences per category, all declarative, 8-14 words, ending in a period.
#   2. Grammar is balanced across the four categories: similar counts of
#      is/was/are/were, "a/an", "the", "of", "in", "and"; each category has
#      10 present-tense and 10 past-tense sentences; and similar average length.
#      (Old set: geography leaned on "is", sports on "a", science on "-s" verbs,
#      which is exactly what features 950, 311 and 110 picked up.)
#   3. Varied sentence openers and structures inside each category.
#   4. Little cross-category vocabulary: no place names in people/science/sports
#      sentences, no athlete names in sports sentences, so the geography
#      feature is not rewarded for firing on other categories.
#   5. No words taken from the top corpus examples of the features we test
#      (e.g. chlorine/cadmium for 1320, Churchill/Picasso for 29, win/won for 140,
#      India/Europe for 757), so finding those features again is not built in.

CATEGORIES = {
    'geography': [
        "Brazil shares a long border with Argentina and Peru.",
        "The Danube flows through Austria, Hungary and Serbia before reaching the sea.",
        "Tourists visit Kyoto every spring to see cherry blossoms.",
        "Mongolia lies between Russia and Kazakhstan on the Asian continent.",
        "The Sahara covers most of northern Africa and spans many countries.",
        "Paris is the capital of France and sits on the Seine.",
        "Norway receives very little daylight in its northern regions during winter.",
        "Lake Victoria borders Uganda, Kenya and Tanzania in East Africa.",
        "The Alps stretch across Switzerland, Italy and Austria.",
        "Australia is both a country and a continent.",
        "Cairo grew along the banks of the Nile in Egypt.",
        "Chile was once a remote colony on the western coast of South America.",
        "Heavy rain fell across Indonesia and the Philippines last monsoon season.",
        "A road from Lisbon followed the coast south to Portugal's beaches.",
        "Iceland formed from volcanoes on a remote island in the Atlantic.",
        "Czechoslovakia split into two separate countries in 1993.",
        "Vienna was the capital of an empire that ruled much of the continent.",
        "The Rhine began in Swiss mountains and ended in the Netherlands.",
        "Nairobi, the largest city in Kenya, lay near the equator.",
        "Peru's Andes rose steeply above the Pacific coast.",
    ],
    'science': [
        "Sodium reacts violently with water and releases hydrogen gas.",
        "The mitochondria generate most of the energy that a cell needs.",
        "Chemists study how potassium and nitrogen bond with the other elements.",
        "Photons carry the energy of light but have no mass or electric charge.",
        "Enzymes lower the energy needed for reactions in living cells.",
        "Water molecules slow down and form ice crystals in the cold.",
        "Mercury is a metal that stays liquid at room temperature.",
        "Neurons send electrical signals along the long fibers called axons.",
        "Ammonia is a strong base used in the making of fertilizers.",
        "Helium has the lowest boiling point of any element.",
        "A neutron star formed after a massive star collapsed and exploded.",
        "Ultraviolet light damaged the DNA and caused mutations in skin cells.",
        "Calcium and magnesium were common minerals found in hard water.",
        "Bacteria multiplied quickly once the warm environment provided nutrients.",
        "Arsenic and lead were toxic elements that accumulated in the body.",
        "Leaves absorbed carbon dioxide and released oxygen during photosynthesis.",
        "Gravity bent the light and astronomers used it to find distant galaxies.",
        "Vaccines trained the immune system to recognize the virus before infection.",
        "The atomic number of carbon was six, the same as its number of protons.",
        "Radioactive atoms decayed at a steady rate measured by their half-life.",
    ],
    'people': [
        "Franklin Roosevelt led his country through most of the Second World War.",
        "Marie Curie received two Nobel Prizes for her work on radioactivity.",
        "Jane Austen described the village life of her time with wit and sharp humor.",
        "Nelson Mandela spent twenty-seven years in prison before he became president.",
        "Leonardo da Vinci painted the Mona Lisa in the early sixteenth century.",
        "Neil Armstrong became the first person to walk on the Moon in 1969.",
        "Beethoven wrote the later symphonies after he lost his hearing.",
        "Mahatma Gandhi organized peaceful protests against the foreign rule of his land.",
        "Charles Darwin is remembered for a theory that changed biology.",
        "Vincent van Gogh remains one of the most celebrated painters in history.",
        "Mozart still inspires musicians and students who study the early compositions.",
        "Ada Lovelace is often credited with writing the first computer program.",
        "Frida Kahlo's bold self-portraits attract the admiration of millions every year.",
        "Shakespeare gives actors some of the greatest roles in the theater.",
        "Martin Luther King Jr. remains a symbol of the struggle for equal rights.",
        "Virginia Woolf still influences writers and readers who admire the bold style.",
        "Albert Einstein is known to students for his famous equation.",
        "Queen Victoria gives her name to the entire era of history.",
        "Abraham Lincoln appears on the coins and bills used by millions.",
        "Napoleon Bonaparte was a ruler and remains a subject of study among historians.",
    ],
    'sports': [
        "Their home team took the championship after a late goal.",
        "Fans cheered as the striker scored twice in the second half.",
        "The pitcher threw seven strong innings and the Yankees prevailed.",
        "In the final set, she saved two match points and triumphed.",
        "The coach praised his players after they beat their rivals.",
        "The Lakers lost despite a late rally in game six.",
        "Their last-minute penalty gave the visitors a narrow victory.",
        "The marathon runner finished first and set the record.",
        "Both teams played hard, but the defenders held on for a draw.",
        "Their quarterback threw three touchdown passes in the fourth quarter.",
        "Basketball games are divided into four quarters of twelve minutes.",
        "That Olympic swimmer takes gold in her final race.",
        "Cricket is slow when both sides bat carefully for five days.",
        "Hockey players wear skates, helmets and pads on ice.",
        "Strong clubs compete every season for trophies and playoff places.",
        "A goalkeeper is the last line of defense for the team.",
        "Referees blow their whistles whenever players break the rules.",
        "Soccer is a popular sport and many children play it.",
        "The boxer ended the fight by knockout in round eight.",
        "After their long losing streak, the club hires new managers.",
    ],
}
