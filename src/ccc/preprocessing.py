"""
Preprocessing of CCC.csv, used in ccc_data_preprocessing.ipynb. CCC.csv itself is never modified.
"""

from __future__ import annotations

import pandas as pd

# Labels of size_cat 1-4. From 100 people on, the ranges and labels are those of DOCA (partices_libelle).
SIZE_LABELS = [
    "Fewer than a hundred (1-99 people)",
    "Hundreds, mass, mob (100-999 people)",
    "Thousands (1,000-9,999 people)",
    "Tens of thousands (10,000 or more people)",
]

# Organizations not written in their text (86 of 1,061 names), keyed by (row of load_ccc(), coded name).
# Typos, cut names and other spellings are replaced by the name as the text writes it.
ORG_FIXES = {
    (8, "Binghamton Asian Student Union"): "Asian Student Union",
    (19, "AFSCME Local 3800"): "AFSCME 3800",
    (27, "Mexican Students of Aztlan"): "Mexican Students of Aztlán",
    (33, "Syracuse Democratic Socialists of America"): "Syracuse chapter of the Democratic Socialists of America",
    (33, "Syracuse University Faculty for Justice in Palestine"): "Syracuse University’s Faculty for Justice in Palestine",
    (43, "Armenian National Committee of Illinois"): "Armenian National Committee (ANC) of IL",
    (56, "Williamstown CO2 Lowering Committee"): "Williamstown CO2 Lowering (COOL) Committee",
    (112, "A Preferred Women's Heath Center"): "A Preferred Women’s Health Center",
    (114, "American Federation of State, County and Municipal Employees Local 3361"): "AFSCME local 3361",
    (164, "Johnson County Community College Unite for Reproductive and Gender Equality"): "Unite for Reproductive and Gender Equality",
    (188, "Deleware Riverkeepers Network"): "Delaware Riverkeepers Network",
    (209, "Princeton Graduate Student Union"): "Princeton Graduate Students United",
    (209, "Teachers and Reachers United at Johns Hopkins University"): "Teachers and Reachers United",
    (214, "Connecticut AFL-CIO"): "CT AFL-CIO",
    (218, "Chabad at Kennesaw State"): "Chabad of Kennesaw",
    (226, "U.S. Palestine Council"): "U.S. Palestinian Council",
    (227, "University of Michigan Iranian Graduate Student Association"): "U-M Iranian Grad Student Association",
    (230, "Northern California Dr. Martin Luther King, Jr. Comunity Foundation"): "Northern California Dr. Martin Luther King, Jr. Community Foundation",
    (235, "Emerson College SJP"): "Emerson Students for Justice in Palestine",
    (239, "Students for a Democratic Society University of Minnesota"): "Students for a Democratic Society",
    (240, "North Fork Environmental Counci"): "North Fork Environmental Council",
    (251, "Students Demand Act"): "Students Demand Action",
    (293, "Austin Students for a Democratic Society"): "Students for a Democratic Society",
    (297, "Wisconsin Federation of Nurses and Health Professionals Local 5000"): "Wisconsin Federation of Nurses and Health Professionals",
    (307, "Middle Eastern North African Student Organization"): "Middle Eastern North African Student Association",
    (315, "Union Migrante"): "Unión Migrante",
    (317, "Clergy and Laity United for Economic Justice"): "Clergy & Laity United for Economic Justice",
    (322, "Harvard Graduate Students Union-UAW"): "Harvard Graduate Students Union-United Auto Workers",
    (352, "Maine Service Employees Association, SEIU Local 1989"): "Maine Service Employees Association",
    (379, "Northland Standing Up for Racial Justice"): "Northland SURJ",
    (401, "SEIU"): "Service Employees International Union",
    (416, "New York Sate Nurses Association"): "New York State Nurses Association",
    (419, "Graduate Employees Organizati"): "Graduate Employees Organization",
    (423, "Missouri Democratic Party"): "Missouri Democrats",
    (437, "Upper Valley Democratic Socialists of Americ"): "Upper Valley Democratic Socialists of America",
    (438, "Milwaukee Area Labor Council Young Workers Committee"): "Milwaukee Area Labor Council",
    (443, "Climate Action Project tof the North Carolina League of Conservation Voters"): "Climate Action Project of the North Carolina League of Conservation Voters",
    (448, "Ohio State chapter of NAACP"): "Ohio State chapter of the NAACP",
    (463, "Association of Flight Attendants-CWA, AFL-CIO"): "Association of Flight Attendants-CWA",
    (465, "Black Lives Matter LA"): "Black Lives Matter Los Angeles",
    (475, "CT Canna Warrirors"): "CT Canna Warriors",
    (479, "32BJ SEIU"): "Local 32BJ",
    (527, "Association of Flight Attendants-CWA"): "Association of Flight Attendants",
    (538, "Hawai'i Nurses' Association"): "Hawaiʻi Nurses’ Association",
    (547, "Stanford Myanmar Students Association"): "Stanford Myanmar Student Association",
    (548, "teachers from Dublin Unified School District"): "Dublin Unified School District",
    (548, "teachers from Pleasonton Unified School District"): "Pleasanton Unified School District",
    (553, "Carpenters Local 22"): "Carpenters Local Union 22",
    (553, "San Francisco’s Lowrider Council"): "San Francisco Lowrider Council",
    (555, "Voices of Health and Healing"): "Voices for Health and Healing",
    (581, "Union College Office of Intercultural Affairs"): "Office of Intercultural Affairs",
    (592, "Party for Socialism and Liberation-Olympic Peninsula"): "Party for Socialism and Liberation",
    (599, "Jamestown Community College Diversity, Equity, and Inclusion Task Force"): "Diversity, Equity, and Inclusion Task Force",
}

# Organizations the text never names (the coders probably used another source): removed.
ORG_DROPS = {
    (10, "New York Young Communist League"), (10, "Revolutionary Internationalist Youth"),
    (10, "Party for Socialism and Liberation"), (10, "Workers Assembly Against Racism"),
    (105, "Massachusetts Council of Churches"), (105, "Armenian Revolutionary Federation"),
    (196, "Eugene-Springfield Solidarity Network"), (196, "Starbucks Workers United"),
    (256, "Palestinian Youth Movement"), (275, "Students Demand Action"),
    (280, "Laborers International Union of North America"), (312, "Earth Quaker Action Team"),
    (354, "Everytown for Gun Safety"), (368, "Alpha Phi Alpha Fraternity"), (370, "National Organization for Women"),
    (386, "League of Women Voters"), (389, "Beldaan Solidarity Network"),
    (391, "Center for Religious Liberty Family Research Council"), (403, "Workers World Party"),
    (413, "Office & Professional Employees International Union"), (413, "SEIU 1199"), (413, "DESC"),
    (446, "Newark AntiViolence Coalition"), (458, "DSA"),
    (519, "New York Communities for Change"), (519, "Make the Road New York"),
    (521, "Vanderbilt Students for Justice in Palestine, Palestine Hurra Collective, Clarksville for Palestine"),
    (535, "Committee for APS Progress"), (554, "Citizen Action"),
    (562, "New York State Nurses Union"),  # the same row also has New York State Nurses Association
    (580, "New York State Nurses Association"), (583, "California Nurses Association"), (585, "One Drumm"),
}


def fix_organizations(df: pd.DataFrame) -> pd.DataFrame:
    """Apply ORG_FIXES and ORG_DROPS to ``organizations`` ("a; b"). A row left with no organization gets NaN."""

    used = set()

    def fix(row, value):
        if pd.isna(value):
            return value
        names = []
        for name in (n.strip() for n in value.split(";")):
            if (row, name) in ORG_DROPS:
                used.add((row, name))
            elif (row, name) in ORG_FIXES:
                used.add((row, name))
                names.append(ORG_FIXES[(row, name)])
            else:
                names.append(name)
        return "; ".join(names) if names else pd.NA

    df = df.copy()
    df["organizations"] = [fix(row, value) for row, value in df["organizations"].items()]
    # Every fix must have found its name: a typo in a key would otherwise do nothing.
    if missing := (set(ORG_FIXES) | ORG_DROPS) - used:
        raise ValueError(f"names not found: {sorted(missing)}")
    return df
