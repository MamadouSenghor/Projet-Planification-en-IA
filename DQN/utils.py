import pandas as pd
import matplotlib.pyplot as plt


def get_results(chemin : str) -> pd.DataFrame:
    """
    Fonction qui importe les résultats. 

    Entrée
        chemin: chemin du log des résultats

    Sortie
        dataframe des résultats
    """
    assert isinstance(chemin,str), f"Le chemin doit être une chaine de caractères, pas {type(chemin)}"
    df = pd.read_csv(chemin).transpose().reset_index()
    df = df.rename(columns=df.iloc[0]).drop(0)
    assert (df.columns==["date","time","reward","length","loss","epsilon"]).all(), "Le log n'a pas le bon format"
    for var in ["reward","loss","epsilon"]:
        df[var] = df[var].astype(float)
    df["length"] = df["length"].astype(int)
    return df.reset_index(drop=True)


def smooth_results(df: pd.DataFrame, col, fenetre: int = 3):
    """
    Fonction qui lisse les résultats. 
    Modifie le dataframe passé. 

    Entrées
        df: dataframe des résultats
        col: colonne(s) à lisser
        fenetre: fenêtre de lissage
    """
    assert isinstance(df,pd.DataFrame), f"df doit être un dataframe, pas {type(df)}"
    assert isinstance(col,(str,list)), f"La colonne doit être une chaine de caractères (ou une liste), pas {type(col)}"
    assert isinstance(fenetre,int), f"La fenêtre doit être un int, pas {type(fenetre)}"
    if isinstance(col,str):
        df[col+"_smooth"] = df[col].rolling(fenetre,center=True).mean()
    else:
        for c in col:
            df[c+"_smooth"] = df[c].rolling(fenetre,center=True).mean()


def plot_results(*dfs: pd.DataFrame, col, noms: list, axe_x: str = "", xmin: int = 1, chemin: str = ""):
    """
    Fonction qui trace les résultats. 

    Entrées
        dfs: dataframes des résultats
        col: colonne(s) à tracer
        noms: nom des modèles (correspond 1 à 1 avec dfs)
        axe_x: nom de la colonne pour l'axe x (range par défaut)
        xmin: début de l'axe des x
        chemin: chemin du répertoire où conserver le graphique (facultatif)
    """
    assert len(dfs)>0, "Il doit y avoir au moins un dataframe"
    assert isinstance(col,(str,list)), f"La colonne doit être une chaine de caractères (ou une liste), pas {type(col)}"
    if isinstance(col,list):
        assert len(col)==2, "Le nombre de colonnes doit être 2"
    assert isinstance(noms,list), f"Les noms doivent être une list, pas {type(noms)}"
    assert len(dfs)==len(noms), "Il doit y avoir autant de noms que de dataframes"
    assert isinstance(axe_x,str), f"L'axe x doit être une chaine de caractères, pas {type(axe_x)}"
    assert isinstance(xmin,int), f"xmin doit être un int, pas {type(xmin)}"
    assert isinstance(chemin,str), f"Le chemin doit être une chaine de caractères, pas {type(chemin)}"
    trad = {"date": "Date", "time": "Heure", "reward": "Récompense", "length": "Nombre d'étapes", "loss": "Perte", "epsilon": "Taux d'exploration", "score": "Score", "timesteps": "Étapes", "updates": "Mises à jour", 
            "reward_smooth": "Récompense", "length_smooth": "Nombre de timesteps", "loss_smooth": "Perte", "epsilon_smooth": "Taux d'exploration", "score_smooth": "Score"}
    if isinstance(col,str):
        for i in range(len(dfs)):
            x_axis = dfs[i][axe_x][xmin-1:] if axe_x!="" else range(xmin,dfs[i].shape[0]+1)
            plt.plot(x_axis,dfs[i][col][xmin-1:],label=noms[i])
        if col in ["reward","reward_smooth"]:
            plt.axhline(y = 0, color = 'r', linestyle = '--')
        plt.title(trad[col])
        if axe_x!="":
            plt.xlabel(trad[axe_x])
        else:
            plt.xlabel("Épisodes")
        plt.ylabel(col)
        plt.legend()
        plt.grid()
        if chemin!="":
            string = chemin+f"/{col}"
            for n in noms:
                string += "_"+n
            plt.savefig(string+".jpg",bbox_inches="tight")
    else:
        fig = plt.figure(figsize=(10,5))
        ax = fig.add_subplot(1,2,1)
        for i in range(len(dfs)):
            x_axis = dfs[i][axe_x][xmin-1:] if axe_x!="" else range(xmin,dfs[i].shape[0]+1)
            ax.plot(x_axis,dfs[i][col[0]][xmin-1:],label=noms[i])
        if col[0] in ["reward","reward_smooth"]:
            ax.axhline(y = 0, color = 'r', linestyle = '--')
        ax.set_title(trad[col[0]])
        if axe_x!="":
            ax.set_xlabel(trad[axe_x])
        else:
            ax.set_xlabel("Épisodes")
        ax.set_ylabel(col[0])
        ax.legend()
        ax.grid()
        ax = fig.add_subplot(1,2,2)
        for i in range(len(dfs)):
            x_axis = dfs[i][axe_x][xmin-1:] if axe_x!="" else range(xmin,dfs[i].shape[0]+1)
            ax.plot(x_axis,dfs[i][col[1]][xmin-1:],label=noms[i])
        if col[1] in ["reward","reward_smooth"]:
            ax.axhline(y = 0, color = 'r', linestyle = '--')
        ax.set_title(trad[col[1]])
        if axe_x!="":
            ax.set_xlabel(trad[axe_x])
        else:
            ax.set_xlabel("Épisodes")
        ax.set_ylabel(col[1])
        ax.legend()
        ax.grid()
        if chemin!="":
            string = chemin+f"/{col[0]}_{col[1]}"
            for n in noms:
                string += "_"+n
            plt.savefig(string+".jpg",bbox_inches="tight")
    plt.show()
    plt.close()


def plot_eval_results(*dfs: pd.DataFrame, noms: list, chemin: str = ""):
    """
    Fonction qui trace les résultats d'évaluation. 

    Entrées
        dfs: dataframes des résultats d'évaluation
        noms: nom des modèles (correspond 1 à 1 avec dfs)
        chemin: chemin du répertoire où conserver le graphique (facultatif)
    """
    assert len(dfs)>0, "Il doit y avoir au moins un dataframe"
    assert isinstance(noms,list), f"Les noms doivent être une list, pas {type(noms)}"
    assert len(dfs)==len(noms), "Il doit y avoir autant de noms que de dataframes"
    assert isinstance(chemin,str), f"Le chemin doit être une chaine de caractères, pas {type(chemin)}"
    moyennes = []
    ecarts_types = []
    for data in dfs:
        moyennes.append(data.score.mean())
        ecarts_types.append(data.score.std())
    plt.errorbar(noms,moyennes,yerr=ecarts_types,fmt="o",capsize=7)
    plt.title("Évaluation des modèles")
    plt.xlabel("Modèle")
    plt.ylabel("Récompense moyenne")
    if chemin!="":
        string = chemin+f"/eval"
        for n in noms:
            string += "_"+n
        plt.savefig(string+".jpg",bbox_inches="tight")
    plt.show()
    plt.close()
