# Erreurs et problèmes trouvés dans DOCA

Registre pour le rapport. `index` = index de `load_doca()`, `eventid` = identifiant de l'événement dans le DOCA original (Stanford, `data_and_articles/original/downloaded_DOCA.csv`). Toutes les lignes listées sont des articles à un seul événement.

## 1. Erreurs des codeurs (trouvées en comparant avec l'article) — non corrigées

Nous gardons la valeur des codeurs comme vérité terrain.

### Lieu (`where`)

| index | eventid | Codé | Article | Type |
|---|---|---|---|---|
| 285 | 9412093 | `EAST 9TH ST, NYC` | East 96th Street | faute de frappe |
| 304 | 9201044 | `AUSTIN HIGH SCHOOL, MAGNOLIA, TX` | Austin High School « in Magnolia », quartier de Houston | quartier codé comme une ville (Magnolia, TX est une autre ville) |
| 260 | 9011033 | `WESLEYAN` | Tennessee Wesleyan College, Athens, TN | label trop vague : sans l'article, il est lu comme Wesleyan University, CT |

### Organisations (`smoname1-4`)

| index | eventid | Codé | Article | Type |
|---|---|---|---|---|
| 476 | 9402004 | `PLANNED PARENTHOOD-SOUTHWESTERN PA` | Planned Parenthood Southeastern Pennsylvania | mauvais nom |
| 149 | 9003014 | `NEW ENGLAND COALITION ON NUCLEAR POWER` | New England Coalition on Nuclear Pollution | mauvais nom |
| 309 | 9210036 | `WOMENS HEALTH ACTION LEAGUE` | Women's Health Action Movement | mauvais nom |
| 39 | 9008079 | `UNITED STATES PUBLIC INSTITUTION RESEA` | United States Public Interest Research Group | faute + nom coupé |
| 629 | 9104018 | `TRANSPORTATION UNION`, `COMMUNICATION UNION` | United Transportation Union, Transportation Communications Workers union | noms incomplets |
| 279 | 9111054 | `NEW YORK HUMAN RIGHTS COMMISSION` | New York City Human Rights Commission | imprécis |

### Organisations d'un autre événement

Les organisations codées n'apparaissent pas dans l'article. L'erreur est déjà dans le DOCA original.

| index | eventid | Article | Organisations codées |
|---|---|---|---|
| 82 | 9511018 | salle de paris à Port Tobacco, MD | 4 syndicats de cheminots (ceux de la grève du rail, index 629) |
| 177 | 9112052 | démolition de bâtiments à Ellis Island | New York Hotel and Motel Trades Council, Association for a Better New York |
| 799 | 9111032 | foyers pour sans-abri dans le Queens | Amnesty International |

## 2. Problèmes de saisie — corrigés

| Problème | Valeurs | Correction |
|---|---|---|
| « THE » au début du nom d'organisation | 12 | retiré par la normalisation LLM (règle « pas de The » ; donne aussi `Campus` et `Red and Black` pour deux journaux étudiants) |
| Deux organisations dans une cellule | `LOCAL 100 AND LOCAL 1199 …` (index 752) | séparées à la main (`clean_smonames`) |
| Valeurs inutilisables | `N` (index 39), `A` (index 388) | mises à NaN (`clean_smonames`) |
| Fautes d'orthographe dans les noms | `OPERATION RESUCE`, `KLU KLUX KLAN`, `PLANNED PARENTHOOD REDERATION OF AMERICA`, `NATIONAL RESOURCES DEFENSE COUNCIL`, `BLUE RIBBON COLITRAN`, `CAPITAL HILL WOMENS POLITICAL CAUCUS`, `CONNECTICUTT`, `AUDOBON`, `AMERCICANS`… | normalisation LLM (`normalize_smonames.py`) |
| Noms coupés vers 40 caractères | une douzaine (`LAWYERS COMMITTEE FOR CIVIL RIGHTS UNDER`) | complétés par la normalisation LLM seulement si certain |
| Orthographe et précision incohérentes de `where` | 536 labels distincts | normalisation LLM en state / city / venue (`normalize_where.py`) |

À décider : `NATIONAL RIGHT TO LIFE COMMITTEE DISABILITIES RIGHTS EDUCATION AND DEFENSE FUND` (index 475) contient deux organisations sans séparateur (l'article cite les deux) ; `NATIONAL ASSOCIATION FOR THE ADVANCE(MENT)` est coupé, et l'article confirme qu'il s'agit de la NAACP.

## 3. Problèmes du fichier fourni (`provided_DOCA.csv`)

| Problème | Lignes | Statut |
|---|---|---|
| Labels des codes de revendication 1400 et 1350 remplacés par des titres d'articles (`14 are Arrested in Princeton Riot`, `3-town garbage plan draws protests`) ; liste officielle : 1400 = Other, 1350 = Not In My Backyard (NIMBY) | 81 en `claim1`, 15 en `claim2` | corrigé (`fix_claim_labels`) |
| Lignes en double exact | 2 | supprimées (`single_event_articles`) |
| Texte avec « Blocked due to copyright. See full page image or microfilm. » (une photo retirée, le texte suit) | 114 | non traité |
| Texte issu d'OCR, avec des erreurs (`Tbe New York Times`, `lambs or christ`) | nombreuses | non traité |
| Échantillon concentré sur 1990–1995 (715 des 779 lignes datées), alors que DOCA couvre 1960–1995 | — | limite à mentionner |

## Note

Pour `PENTAGON, WASHINGTON, DC` (index 663), la normalisation LLM donne Arlington, VA (lieu réel du Pentagone) au lieu de Washington, DC (valeur du codeur). Ce n'est pas une erreur du codeur ; c'est le seul cas où la normalisation s'écarte du codeur, et nous l'avons gardé.
