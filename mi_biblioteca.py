import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import KFold, cross_val_score


def crear_taula_converses(llista_converses, origen, prefix):
    """Converteixo una llista de converses en una taula amb una fila per conversa."""
    files = []
    for posicio, conversa in enumerate(llista_converses, start=1):
        # Agafo les respostes de l'enquesta de la persona que demana ajuda
        enquesta = conversa["survey_score"]["seeker"]
        # Preparo la fila d'aquesta conversa amb les dades que m'interessen
        fila = {
            "id_conversa": f"{prefix}{posicio:04d}",
            "origen": origen,
            "tipus_experiencia": conversa["experience_type"],
            "emocio": conversa["emotion_type"],
            "problema": conversa["problem_type"],
            "malestar_inicial": enquesta.get("initial_emotion_intensity"),
            "malestar_final": enquesta.get("final_emotion_intensity"),
            "empatia": enquesta.get("empathy"),
            "rellevancia": enquesta.get("relevance"),
            "nombre_torns": len(conversa["dialog"]),
        }
        files.append(fila)
    # Converteixo la llista de files en una taula
    return pd.DataFrame(files)


def crear_taula_torns(llista_converses, prefix):
    """Converteixo una llista de converses en una taula amb una fila per torn de parla."""
    files = []
    for posicio, conversa in enumerate(llista_converses, start=1):
        for numero_torn, torn in enumerate(conversa["dialog"], start=1):
            # Preparo la fila d'aquest torn amb les dades que m'interessen
            fila = {
                "id_conversa": f"{prefix}{posicio:04d}",
                "numero_torn": numero_torn,
                "qui_parla": torn["speaker"],
                "estrategia": torn["annotation"].get("strategy"),
                "valoracio": torn["annotation"].get("feedback"),
                "nombre_paraules": len(torn["content"].split()),
            }
            files.append(fila)
    # Converteixo la llista de files en una taula
    return pd.DataFrame(files)


def unificar_valors(taula, columna, equivalencies):
    """Substitueixo els valors d'una columna pels que indica el diccionari d'equivalències."""
    taula[columna] = taula[columna].replace(equivalencies)
    return taula


def convertir_a_numeros(taula, columnes):
    """Converteixo a números les columnes indicades d'una taula."""
    for columna in columnes:
        taula[columna] = pd.to_numeric(taula[columna])
    return taula


def grafic_recompte(taula, columna, titol, etiqueta_x, etiqueta_y):
    """Dibuixo un gràfic de barres amb el nombre de files de cada valor d'una columna."""
    plt.figure(figsize=(6, 4))
    sns.countplot(data=taula, x=columna, color="steelblue")
    plt.title(titol)
    plt.xlabel(etiqueta_x)
    plt.ylabel(etiqueta_y)
    plt.show()


def percentatges_per_grup(taula, columna_grup, columna_categoria):
    """Calculo, per a cada grup, quin percentatge de files correspon a cada categoria."""
    return pd.crosstab(taula[columna_grup], taula[columna_categoria], normalize="index") * 100


def resum_per_grup(taula, columna_grup, columna_valor):
    """Calculo, per a cada grup, el nombre de files i la mitjana, la mediana i la desviació estàndard d'una columna."""
    resum = taula.groupby(columna_grup)[columna_valor].agg(["count", "mean", "median", "std"])
    return resum.round(2).sort_values("count", ascending=False)


def prova_kruskal(taula, columna_grup, columna_valor):
    """Faig la prova de Kruskal-Wallis per comparar una columna numèrica entre diversos grups."""
    valors_per_grup = []
    for grup in taula[columna_grup].unique():
        # Agafo els valors de la columna que corresponen a aquest grup
        valors_per_grup.append(taula[taula[columna_grup] == grup][columna_valor])
    resultat = stats.kruskal(*valors_per_grup)
    return resultat.statistic, resultat.pvalue


def correlacions_spearman(taula, columna_objectiu, columnes):
    """Calculo la correlació de Spearman entre una columna i cadascuna de les columnes indicades."""
    files = []
    for columna in columnes:
        # Calculo la correlació i el p-valor entre la columna objectiu i aquesta columna
        resultat = stats.spearmanr(taula[columna_objectiu], taula[columna])
        files.append({"variable": columna, "rho": resultat.statistic, "p_valor": resultat.pvalue})
    # Converteixo els resultats en una taula ordenada de la correlació més alta a la més baixa
    return pd.DataFrame(files).sort_values("rho", ascending=False).round(4)


def prova_mann_whitney(taula, columna_grup, grup_1, grup_2, columna_valor):
    """Faig la prova U de Mann-Whitney per comparar una columna numèrica entre dos grups."""
    # Agafo els valors de la columna que corresponen a cada grup
    valors_1 = taula[taula[columna_grup] == grup_1][columna_valor]
    valors_2 = taula[taula[columna_grup] == grup_2][columna_valor]
    resultat = stats.mannwhitneyu(valors_1, valors_2)
    return resultat.statistic, resultat.pvalue


def agregar_per_grup(taula, columna_grup, columna_valor, operacio, nom_nou):
    """Resumeixo una columna en un sol valor per grup amb l'operació indicada i li poso un nom nou."""
    return taula.groupby(columna_grup)[columna_valor].agg(operacio).rename(nom_nou)


def grafic_correlacions(taula_correlacions, titol):
    """Dibuixo un gràfic de barres horitzontals amb la correlació (rho) de cada variable."""
    # Ordeno les variables de la correlació més baixa a la més alta
    taula_ordenada = taula_correlacions.sort_values("rho")
    plt.figure(figsize=(8, 6))
    # Ombrejo la zona de correlacions pràcticament nul·les (entre -0,1 i 0,1)
    plt.axvspan(-0.1, 0.1, color="lightgrey", alpha=0.5)
    plt.barh(taula_ordenada["variable"], taula_ordenada["rho"], color="steelblue")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title(titol)
    plt.xlabel("Correlació de Spearman (rho)")
    plt.tight_layout()
    plt.show()


def grafic_mitjanes_per_grups(taula, columna_x, columna_linies, columna_valor, titol, etiqueta_x, etiqueta_y, etiqueta_linies):
    """Dibuixo la mitjana d'una columna per a cada valor de l'eix horitzontal, amb una línia per grup i l'interval de confiança del 95 %."""
    plt.figure(figsize=(7, 5))
    sns.pointplot(data=taula, x=columna_x, y=columna_valor, hue=columna_linies,
                  errorbar=("ci", 95), seed=0, dodge=False, palette="crest", capsize=0.1)
    plt.title(titol)
    plt.xlabel(etiqueta_x)
    plt.ylabel(etiqueta_y)
    plt.legend(title=etiqueta_linies)
    plt.tight_layout()
    plt.show()


def regressio_lineal(taula, columna_objectiu, columnes):
    """Ajusto una regressió lineal amb les columnes indicades i torno el model ajustat."""
    # Preparo les variables explicatives i hi afegeixo la constant
    variables = sm.add_constant(taula[columnes])
    # Ajusto el model
    return sm.OLS(taula[columna_objectiu], variables).fit()


def comparar_models(models, noms):
    """Comparo models de regressió que van afegint variables: R², R² ajustat, increment de R² i p-valor de l'increment."""
    files = []
    for posicio, model in enumerate(models):
        if posicio == 0:
            # El primer model el comparo amb no tenir cap variable
            increment = model.rsquared
            p_valor = model.f_pvalue
        else:
            # Cada model el comparo amb l'anterior
            anterior = models[posicio - 1]
            increment = model.rsquared - anterior.rsquared
            estadistic, p_valor, graus = model.compare_f_test(anterior)
        files.append({
            "model": noms[posicio],
            "r2": model.rsquared,
            "r2_ajustat": model.rsquared_adj,
            "increment_r2": increment,
            "p_valor_increment": p_valor,
        })
    # Converteixo els resultats en una taula
    return pd.DataFrame(files).round(4)


def taula_coeficients(model):
    """Torno una taula amb el coeficient, l'interval de confiança del 95 % i el p-valor de cada variable d'un model."""
    interval = model.conf_int()
    taula = pd.DataFrame({
        "coeficient": model.params,
        "interval_inferior": interval[0],
        "interval_superior": interval[1],
        "p_valor": model.pvalues,
    })
    return taula.round(4)


def validacio_creuada(model, taula, columna_objectiu, conjunts_variables, noms):
    """Calculo, per a cada conjunt de variables, el R² d'un model en validació creuada de 5 parts."""
    # Preparo el repartiment de les files en 5 parts, barrejades a l'atzar però sempre igual
    parts = KFold(n_splits=5, shuffle=True, random_state=0)
    files = []
    for posicio, columnes in enumerate(conjunts_variables):
        # Entreno el model amb 4 parts i el poso a prova amb la que queda, 5 vegades
        puntuacions = cross_val_score(model, taula[columnes], taula[columna_objectiu], cv=parts, scoring="r2")
        files.append({
            "model": noms[posicio],
            "r2_mitja": puntuacions.mean(),
            "r2_minim": puntuacions.min(),
            "r2_maxim": puntuacions.max(),
        })
    # Converteixo els resultats en una taula
    return pd.DataFrame(files).round(4)


def exportar_csv(taula, carpeta, nom_fitxer):
    """Deso una taula en un fitxer CSV dins de la carpeta indicada, i creo la carpeta si no existeix."""
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, nom_fitxer)
    taula.to_csv(ruta, index=False, encoding="utf-8")
    return ruta