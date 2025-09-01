# Projet IFT702 - Planification en intelligence artificielle
Implémentation et exploration d'algorithmes de planification en apprentissage par renforcement dans un environnement simulé. 

### Auteurs
Elberson DJOGAP TEF (djoe1701)  
Mamadou Senghor (senm1912)  
Yuhan Ménard-Tétreault (meny1301)

### Répertoire de code
Ce répertoire contient l'implémentation de 2 algorithmes d'apprentissage par renforcement appliqués à l'environnement **Car-Racing** d'Atari : 
* Proximal Policy Optimization (PPO)
* Deep Q-Network (DQN)

Ce répertoire a servi à établir des baselines et à explorer des améliorations pour les différents algorithmes. 


## **1.** Installer les dépendances
Pour installer les librairies nécessaires à ce projet, il suffit d'entrer la commande `pip install -r requirements.txt` dans un terminal.  
Certaines dépendances sont communes aux 2 algorithmes alors que d'autres leur sont spécifiques. Le fichier *requirements.txt* contient les informations à ce sujet. 


## **2.** Environnement
L'environnement choisi pour appliquer les algorithmes d'apprentissage est le jeu **Car-Racing** d'Atari, fourni par la librairie [Gymnasium](https://gymnasium.farama.org/index.html).  
Une démo du jeu est disponible dans le notebook *test.ipynb* de ce répertoire.  
Toute la documentation concernant cet environnement est disponible [ici](https://gymnasium.farama.org/environments/box2d/car_racing/). 


## **3.** Algorithmes
Les algorithmes implémentés sont **PPO** et **DQN**. 

### Deep Q-Network (DQN)
L'implémentation de DQN vient en grande partie d'un code open-source trouvé sur [GitHub](https://github.com/wiitt/DQN-Car-Racing/tree/main).  
Pour ce projet, quelques modifications ont été apportées au code. Notamment des commentaires ainsi que l'implémentation d'un *arrêt prématuré* (early_stopping) et d'une *priorisation d'expériences* (PER).  

Tous les scripts nécessaires à l'entrainement d'agents DQN ainsi qu'à leur analyse se trouvent dans le dossier *DQN*. 
* *README.md* : fichier de **documentation** provenant du code original. 
  * le dossier *readme_images* contient les images présentes dans cette documentation
* *main.ipynb* : notebook principal pour lancer l'**entrainement** de modèles
  * le script *DQN_model.py* contient l'implémentation d'un agent DQN
* *results.ipynb* : notebook servant à la génération de figures pour l'**analyse** de modèles
  * le script *utils.py* contient toutes les fonctions utiles pour générer les figures
* les dossiers *results* et *trainings* servent à accueillir les **sorties** des différentes tâches (entrainement et évaluation). 

Voici la configuration pour l'entrainement de la **baseline** de DQN : 

    # main.ipynb
    driver = DQN.Agent(state_space_shape=(4, 84, 84), action_n=5, double_q=False, gamma = 0.95, epsilon = 0.05, epsilon_decay = 1, epsilon_min = 0.05, PER=False)
    batch_n = 32
    play_n_episodes = 1000
    early_stopping = 0
    when2learn = 1
    when2sync = 5000

    # DQN_model.py
    lr = 0.0002   # dans torch.optim.Adam
    max_size = 300000   # dans LazyMemmapStorage

Puis, voici celle pour l'entrainement de la version **améliorée** (v2) de DQN : 

    # main.ipynb
    driver = DQN.Agent(state_space_shape=(4, 84, 84), action_n=5, double_q=False, gamma = 0.95, epsilon = 1, epsilon_decay = 0.9999925, epsilon_min = 0.05, PER=True)
    batch_n = 32
    play_n_episodes = 2000
    early_stopping = 62.5
    when2learn = 4
    when2sync = 5000

    # DQN_model.py
    lr = 0.0002   # dans torch.optim.Adam
    alpha = 0.6   # dans TensorDictPrioritizedReplayBuffer
    beta = 0.4   # dans TensorDictPrioritizedReplayBuffer
    max_size = 300000   # dans LazyMemmapStorage

### Proximal Policy Optimization (PPO)
L'implémentation de PPO s'est faite de A à Z pour ce projet en suivant les lignes directrices de [Stable Baselines 3](https://stable-baselines3.readthedocs.io/en/master/).  
Les notebooks permettant d'entrainer et d'évaluer des agents PPO se trouvent dans le dossier *PPO*. 
* *PPO_basique.ipynb* : notebook pour l'**entrainement** et l'**évaluation** d'un agent PPO "de base". 
* *PPO_car_racing_notebook.ipynb* : notebook pour l'**entrainement** et l'**évaluation** d'un agent PPO amélioré. 

Les configurations pour l'entrainement de la **baseline** et de la version **améliorée** (PPO++) se trouvent directement dans les notebooks *PPO_basique.ipynb* et *PPO_car_racing_notebook.ipynb* respectivement. 


## **4.** Exécution
L'entièreté du code est écrit dans le langage de programmation **Python**.  
Toutes les exécutions se font dans des **notebooks** de type *Jupyter Notebook* (ils s'exécutent aussi dans Google Colab, Visual Studio Code ou tout autre IDE supportant le format *ipynb*).  

Pour **entrainer** un modèle, il suffit d'exécuter les cellules nécessaires dans le notebook *DQN/main.ipynb* (DQN), *PPO/PPO_basique.ipynb* (PPO base) ou *PPO/PPO_car_racing_notebook.ipynb* (PPO++).  

Pour **évaluer** un modèle, il suffit d'exécuter les cellules nécessaires dans le notebook *DQN/results.ipynb* (DQN), *PPO/PPO_basique.ipynb* (PPO) ou *PPO/PPO_car_racing_notebook.ipynb* (PPO).  
