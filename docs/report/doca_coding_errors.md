# Erreurs et problèmes trouvés dans DOCA

Registre pour le rapport. `index` = index de `load_doca()`, `eventid` = identifiant de l'événement dans le DOCA original (Stanford, `data/original/downloaded_DOCA.csv`). Sauf mention contraire, toutes les lignes listées sont des articles à un seul événement.

Le fichier fourni n'est jamais modifié à la main : ses corrections sont appliquées par `patch_doca`, `clean_smonames` et `fix_claim_labels` dans le helper. Les sorties du LLM (`doca_smo_*.csv`) sont corrigées à la main directement, car un nouveau run du LLM ne donne de toute façon pas le même résultat. Les sorties brutes du dernier run sont archivées dans `archive/doca_smo_*_llm_raw.csv`.

## 1. Erreurs des codeurs (trouvées en comparant avec l'article) — non corrigées sauf mention contraire

Nous gardons la valeur des codeurs comme vérité terrain, sauf quand l'erreur est évidente et rend la cible fausse (article 754 retiré, `police1` de l'index 447).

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

### Groupes initiateurs (`igrp`) manquants

| index | eventid | Article | Remarque |
|---|---|---|---|
| 567 | 9505020 | le président de Brown demande une politique claire sur le Title IX | aucun groupe initiateur codé, vide aussi dans le DOCA original |
| 681 | 9112048 | une cour du Minnesota confie Sharon Kowalski à sa compagne (article à plusieurs événements) | idem |

Laissés vides. On aurait pu les coder à la main d'après l'article.

### Organisations d'un autre événement

Les organisations codées n'apparaissent pas dans l'article. L'erreur est déjà dans le DOCA original.

À décider pour l'entraînement : retirer ces 3 articles ? Sinon le modèle apprend à donner des organisations absentes du texte.

| index | eventid | Article | Organisations codées |
|---|---|---|---|
| 82 | 9511018 | salle de paris à Port Tobacco, MD | 4 syndicats de cheminots (ceux de la grève du rail, index 629) |
| 177 | 9112052 | démolition de bâtiments à Ellis Island | New York Hotel and Motel Trades Council, Association for a Better New York |
| 799 | 9111032 | foyers pour sans-abri dans le Queens | Amnesty International |

### Article retiré

| index | eventid | Article | Raison |
|---|---|---|---|
| 754 | 9001049 | des groupes protestent contre une pub Nissan qui glorifie la vitesse | `act1-4` et `form1-4` vides, alors que le `what` du codeur dit LETTER WRITING CAMPAIGN et que le texte dit « have written letters to Nissan and CBS ». En 1990 les codeurs mettaient 99 (`Missing activity`) quand aucune activité n'était décrite : la case vide est un oubli, et la cible serait fausse. Erreur déjà dans le DOCA original. Retiré par `patch_doca` (il reste 643 articles à un seul événement). |

### Police (`police1`) — corrigé

| index | eventid | Codé | Article | Correction |
|---|---|---|---|---|
| 447 | 9109029 | `police1 = 0` (police non mentionnée) | « Local police officers and Federal marshals arrested 95 abortion protesters » dès la première phrase ; l'original compte 95 arrestations (`arrestex = 95`) | `police1 = 1` (`patch_doca`). Erreur déjà dans le DOCA original |

## 2. Problèmes de saisie — corrigés

| Problème | Valeurs | Correction |
|---|---|---|
| « THE » au début du nom d'organisation | 12 | laissé au LLM, sans règle : retiré quand il ne fait pas partie du nom (`THE AMERICAN CIVIL LIBERTIES UNION`), gardé pour les journaux étudiants (`The Red and Black`, `The Campus`). Une première version avec la règle « pas de The » donnait `Campus` (archivée dans `archive/doca_smo_*_no_the.csv`) |
| Deux organisations dans une cellule | `LOCAL 100 AND LOCAL 1199 …` (index 752) | séparées à la main (`clean_smonames`) |
| Valeurs inutilisables | `N` (index 39), `A` (index 388) | mises à NaN (`clean_smonames`) |
| Groupe initiateur : `igrp1c2` identique à `igrp1c1` (Social Movement Actors) | index 94 | mis à `NA` (`patch_doca`) |
| Activités : `Missing activity` (code 99), même sens qu'un `act1` vide dans le DOCA original | 52 lignes (seule sur 48, à côté d'une vraie activité sur 249, 419, 676, 784) | mis à NaN (`clean_acts`) |
| Activités : même activité deux fois, ou trou entre deux activités | doublon index 138 ; trous index 595, et 784 après retrait de `Missing activity` | doublon retiré (`clean_acts`) ; trous laissés, la cible étant l'ensemble des cases remplies |
| Fautes d'orthographe dans les noms | `OPERATION RESUCE`, `KLU KLUX KLAN`, `PLANNED PARENTHOOD REDERATION OF AMERICA`, `NATIONAL RESOURCES DEFENSE COUNCIL`, `BLUE RIBBON COLITRAN`, `CAPITAL HILL WOMENS POLITICAL CAUCUS`, `CONNECTICUTT`, `AUDOBON`, `AMERCICANS`… | normalisation LLM (`normalize_smonames_LLM.py`) |
| Noms coupés vers 40 caractères | une douzaine (`LAWYERS COMMITTEE FOR CIVIL RIGHTS UNDER`) | complétés par la normalisation LLM seulement si certain |
| Orthographe et précision incohérentes de `where` | 536 labels distincts | normalisation LLM en state / city / venue (`normalize_where_LLM.py`) |

### Corrigés à la main dans les sorties du LLM (`doca_smo_normalized.csv`, `doca_smo_canonical.csv`)

Le LLM ne voit que le nom. Après lecture de l'article, nous avons corrigé à la main les noms qu'il n'a pas pu associer (392, 114), qu'il a mal associés (475, 784) ou laissés coupés (511), et les deux seuls noms du set écrits avec leur sigle entre parenthèses. La première exécution (archivée dans `archive/doca_smo_*_no_the.csv`) donnait déjà les 4 dernières corrections : c'est de la variance du LLM. Après correction, les deux exécutions ne diffèrent plus que par le « The » et `&` → `and`.

| index | Codé | Correction | Raison |
|---|---|---|---|
| 392 | `NATIONAL ASSOCIATION FOR THE ADVANCEMENT` | National Association for the Advancement of Colored People | nom coupé : NAACP ou NAAWP (« of White People », aussi dans DOCA) ; l'article dit NAACP |
| 114 | `THE NATIONAL ASSOCIATION FOR THE ADVANCE` | National Association for the Advancement of Colored People | idem |
| 475 | `NATIONAL RIGHT TO LIFE COMMITTEE DISABILITIES RIGHTS EDUCATION AND DEFENSE FUND` | National Right to Life Committee + Disability Rights Education and Defense Fund (deux lignes dans le CSV, et le nom combiné retiré du set) | deux organisations sans séparateur ; la seconde est aussi codée en `smoname2`, gardée une fois |
| 511 | `AMERICAN CIVIL LIBERTIES UNION OF SOUTHE` | American Civil Liberties Union of Southern California | nom coupé laissé tel quel par le LLM ; l'article dit Southern California |
| 237, 784 | `PLANNED PARENTHOOD` | Planned Parenthood (ajouté au set) | le LLM l'associait à Planned Parenthood Federation of America ; l'article de 784 parle de Planned Parenthood of Houston and Southeast Texas, le nom seul ne dit pas laquelle |
| — | `ACT UP` (7 variantes), `GUN RESPONSIBILITY IN EVERY FAMILY (GRIEF)` | AIDS Coalition to Unleash Power, Gun Responsibility in Every Family | sigle entre parenthèses retiré, comme pour les autres organisations |

## 3. Problèmes du fichier fourni (`provided_DOCA.csv`)

| Problème | Lignes | Statut |
|---|---|---|
| Labels des codes de revendication 1400 et 1350 remplacés par des titres d'articles (`14 are Arrested in Princeton Riot`, `3-town garbage plan draws protests`) ; liste officielle : 1400 = Other, 1350 = Not In My Backyard (NIMBY) | 81 en `claim1`, 15 en `claim2` | corrigé (`fix_claim_labels`) |
| Label du code 1713 remplacé par un titre d'article (`Indian Hunting Rights Ignite a Wisconsin`) ; liste officielle : Historical Grievances, Anti-Land Seizures | index 418, 741 (`claim1`) | corrigé (`patch_doca`) |
| Label du code 2022 faux : `non-Latino group` au lieu de `non-Mexican Latino Group` (le sens s'inverse ; les articles parlent de Portoricains et de Cubains) | index 229 (`claim2`), 391 (`claim1`) | corrigé (`patch_doca`) |
| Revendication manquante : code 2510 (English-Only, sa seule utilisation dans tout DOCA) jamais traduit en label | index 667 (`claim2` vide) | corrigé (`patch_doca`) |
| Labels raccourcis ou reformulés, même sens (`Access for Disabled` sans la parenthèse officielle…) | ~56 cellules, ~15 codes | non traité |
| Nombre de participants : seule la catégorie estimée (`partices`) a été gardée, pas le nombre exact (`particex`). Le codeur ne remplit la catégorie que si l'article reste vague, donc la plupart des `partices_libelle` vides sont des événements avec un nombre exact | 350 vides sur 821 (280 sur les 643 articles à un seul événement) | catégorie recalculée à partir du nombre exact du DOCA original, mêmes tranches (`fill_partices`, après `drop_duplicate_events`) ; il reste 7 vides, sans nombre ni catégorie dans l'original |

Les lignes sont associées à leur événement du DOCA original par `src/doca/preprocessing/match_original.py` (même `where` et même date, puis score sur les organisations, `partices`, `police1`, le nombre d'activités et le titre retrouvé au début du texte) : 809 lignes sur 821 ont un seul meilleur candidat. Les 12 autres forment 6 égalités (2 lignes d'un même article face aux 2 mêmes événements) ; les lignes d'un article suivant l'ordre de leurs eventid dans les 74 articles vérifiables, la i-ème ligne reçoit le i-ème événement. Les 821 lignes ont ainsi chacune un eventid distinct, ajouté en premier par `add_eventid`. Sur les 790 lignes associées aussi par l'agent Opus (méthode différente), l'eventid est le même pour toutes. Un `where` de l'original contient un double espace (`RACIALLY MIXED SUBURB  NEAR LA`, index 359) ; les espaces sont normalisés avant la comparaison.

Ces problèmes ont été trouvés en comparant chaque label au code du DOCA original (790 lignes associées sans ambiguïté, vérification faite par deux agents indépendants, Opus 5.5 et Sonnet 5.5, avec les mêmes conclusions). Aucun label n'est remplacé par un autre label valide, et les colonnes `igrp`, `act`, `partices` et `police1` n'ont aucune erreur.
| Lignes en double exact | 2 | supprimées (`drop_duplicate_events`), avant toute normalisation |
| Texte avec « Blocked due to copyright. See full page image or microfilm. » (une photo retirée, le texte suit) | 114 | gardé, comme le reste du bruit OCR |
| Texte issu d'OCR, avec des erreurs (`Tbe New York Times`, `lambs or christ`) | nombreuses | non traité |
| Échantillon concentré sur 1990–1995 (715 des 779 lignes datées), alors que DOCA couvre 1960–1995 | — | limite à mentionner |

## Note

Pour `PENTAGON, WASHINGTON, DC` (index 663), la normalisation LLM donne Arlington, VA (lieu réel du Pentagone) au lieu de Washington, DC (valeur du codeur). Ce n'est pas une erreur du codeur ; c'est le seul cas où la normalisation s'écarte du codeur, et nous l'avons gardé.
