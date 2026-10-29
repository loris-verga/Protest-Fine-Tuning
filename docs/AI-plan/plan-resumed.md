# **Plan Stratégique Résumé : Extraction d'Événements de Manifestation (GLOCON & DOCA)**

Ce document synthétise la feuille de route du projet d'apprentissage automatique visant à extraire des variables structurées (Date, Lieu, Organisateur, Participants) d'articles de presse, dans le cadre du projet TIDE.

## **1\. L'approche LLM est-elle une bonne première étape ?**

**Oui, c'est un changement de paradigme indispensable.** Historiquement, la tâche GLOCON a été traitée avec BERT, qui fonctionne par *Classification de Tokens* (sélection de mots exacts dans le texte)1. Cette approche est rigide, échoue sur les textes longs (limite de 512 tokens) et ne peut pas inférer d'informations implicites, ce qui explique son score F1 décevant de moins de 50 %2.  
À l'inverse, les LLMs génèrent du texte structuré et comprennent les nuances rhétoriques propres au discours journalistique2. Cependant, entraîner BERT reste une étape obligatoire pour établir une *baseline* scientifique stricte avec les mêmes données, afin de prouver formellement la supériorité du LLM.

## **2\. Choix du Modèle et Optimisation Matérielle**

Face aux contraintes matérielles (Kaggle T4 avec 15 Go VRAM, GTX 2060 avec 6 Go, et un budget RunPod limité), l'architecture suivante est recommandée :

> * **Modèle LLM :** Qwen-2.5-7B-Instruct (ou sa version 3B). Il est massivement optimisé pour la génération de code/JSON et possède d'excellentes capacités multilingues natives, indispensables pour les sources hétérogènes de DOCA6.  
> * **Méthode d'Entraînement :** Utiliser **QLoRA** (quantification en 4-bit) combiné à la bibliothèque **Unsloth**. Unsloth optimise les calculs et réduit la consommation de VRAM de 70 %, permettant d'entraîner le modèle sur les GPU Kaggle sans erreur de mémoire (Out Of Memory)8.  
> * **Génération Contrainte :** Pour garantir que le LLM produise un JSON parfait sans jamais dévier, intégrez la librairie **Outlines** (ou vLLM) lors de l'inférence. Elle force mathématiquement le modèle à respecter la structure JSON demandée au niveau du token11.

## **3\. Répartition de la Charge de Travail (3 Étudiants)**

Pour éviter les goulots d'étranglement avec les quotas Kaggle (30h/semaine/personne), divisez le projet de manière asynchrone :

> * **Membre A (Fondations & BERT) :** Responsable du nettoyage des données (GLOCON et DOCA). Il entraîne le modèle de référence BERT en local sur la GTX 2060 (qui suffit largement pour un petit modèle) et calcule l'évaluation de base (Exact Match Token).  
> * **Membre B (Usine LLM GLOCON) :** Transforme les données en "prompts d'instruction" stricts. Il gère le script de fine-tuning QLoRA via Unsloth sur les GPU Kaggle, surveille les courbes d'apprentissage et optimise les hyperparamètres.  
> * **Membre C (Échelle DOCA & Évaluation JSON) :** Responsable du pipeline d'inférence. Il implémente la génération contrainte avec *Outlines*. Il développe une métrique d'évaluation sémantique pour le LLM (F1 Génératif tolérant les synonymes)13 et s'attaque aux longs articles de DOCA en utilisant intelligemment les heures RunPod (RTX 4090\) si Kaggle sature.

## **4\. Investissement Temporel Estimé**

L'investissement est d'environ **10 à 15 heures par semaine par étudiant** sur un semestre standard (12 semaines).

> * **Phase 1 (Semaines 1-3) :** Nettoyage des données et établissement de la baseline BERT (Membre A).  
> * **Phase 2 (Semaines 4-6) :** Configuration de l'environnement Unsloth/QLoRA et fine-tuning intensif sur GLOCON via Kaggle (Membre B).  
> * **Phase 3 (Semaines 7-9) :** Implémentation d'Outlines (Membre C). Comparaison rigoureuse LLM vs BERT et extension du pipeline au dataset DOCA pour extraire la matrice de collaborations.  
> * **Phase 4 (Semaines 10-12) :** Analyse qualitative des biais et erreurs (ex: pourquoi BERT échoue là où le LLM réussit). Synthèse globale et rédaction du rapport de recherche.

#### **Sources des citations**

> 1. (PDF) Performance analysis of different BERT implementation for, [https\://www\.researchgate.net/publication/390378224\_Performance\_analysis\_of\_different\_BERT\_implementation\_for\_event\_burst\_detection\_from\_social\_media\_text](https://www.researchgate.net/publication/390378224_Performance_analysis_of_different_BERT_implementation_for_event_burst_detection_from_social_media_text)  
> 2. PAPEA: A modular pipeline for the automation of protest event, [https\://www\.cambridge.org/core/journals/political-science-research-and-methods/article/papea-a-modular-pipeline-for-the-automation-of-protest-event-analysis/90205C53AAAAA675F21AC19178418E68](https://www.cambridge.org/core/journals/political-science-research-and-methods/article/papea-a-modular-pipeline-for-the-automation-of-protest-event-analysis/90205C53AAAAA675F21AC19178418E68)  
> 3. Zero-Shot Ranking Socio-Political Texts with Transformer Language, [https\://aclanthology.org/2022.case-1.17.pdf](https://aclanthology.org/2022.case-1.17.pdf)  
> 4. fair evaluation of french large language models for clinical named, [https\://access.archive-ouverte.unige.ch/access/metadata/b322a0d0-bdd2-47cb-bbef-d0e41d9b552e/download](https://access.archive-ouverte.unige.ch/access/metadata/b322a0d0-bdd2-47cb-bbef-d0e41d9b552e/download)  
> 5. Extracting protest events from newspaper articles with ChatGPT, [https\://www\.researchgate.net/publication/398268411\_Extracting\_protest\_events\_from\_newspaper\_articles\_with\_ChatGPT](https://www.researchgate.net/publication/398268411_Extracting_protest_events_from_newspaper_articles_with_ChatGPT)  
> 6. Complete Guide to Fine-tuning Qwen2.5 VL Model \- F22 Labs, [https\://www\.f22labs.com/blogs/complete-guide-to-fine-tuning-qwen2-5-vl-model/](https://www.f22labs.com/blogs/complete-guide-to-fine-tuning-qwen2-5-vl-model/)  
> 7. Llama 3.1 8B vs Mistral 7B v0.3 vs Qwen 2.5 7B vs Gemma 2 9B, [https\://www\.generalcompute.com/blog/the-7-8b-battle-llama-3-1-8b-vs-mistral-7b-vs-qwen-2-5-7b-vs-gemma-2-9b](https://www.generalcompute.com/blog/the-7-8b-battle-llama-3-1-8b-vs-mistral-7b-vs-qwen-2-5-7b-vs-gemma-2-9b)  
> 8. Fine-tuning LLMs on Intel GPUs with Unsloth, [https\://unsloth.ai/docs/get-started/install/intel](https://unsloth.ai/docs/get-started/install/intel)  
> 9. Fine-Tuning Gemma 4 on a Free GPU \- Medium, [https\://medium.com/@rajveer.rathod1301/fine-tuning-gemma-4-on-a-free-gpu-and-running-it-locally-on-your-mac-f85ac7fea623](https://medium.com/@rajveer.rathod1301/fine-tuning-gemma-4-on-a-free-gpu-and-running-it-locally-on-your-mac-f85ac7fea623)  
> 10. Unsloth Integration \- Hugging Face, [https\://huggingface.co/docs/trl/unsloth\_integration](https://huggingface.co/docs/trl/unsloth_integration)  
> 11. Outlines for Structured Generation \- Constrained LLM Output Guide, [https\://zenvanriel.com/ai-engineer-blog/outlines-structured-generation/](https://zenvanriel.com/ai-engineer-blog/outlines-structured-generation/)  
> 12. Outlines Documentation — Structured Generation for LLMs, [https\://www\.beri.net/learning/outlines-structured-generation-docs](https://www.beri.net/learning/outlines-structured-generation-docs)  
> 13. Exact Match and F1: Precision Metrics for NLP Evaluation \- Interactive, [https\://mbrenndoerfer.com/writing/exact-match-f1-nlp-evaluation-metrics](https://mbrenndoerfer.com/writing/exact-match-f1-nlp-evaluation-metrics)  
> 14. What is F1 Score for Document Extraction? \- LlamaIndex, [https\://www\.llamaindex.ai/glossary/f1-score-for-document-extraction](https://www.llamaindex.ai/glossary/f1-score-for-document-extraction)