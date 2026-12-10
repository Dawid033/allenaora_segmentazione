"""Confronto tra due configurazioni di K-Means con k = 4 sui clienti del modello

-Configurazione originale: R,F e M con F = numero totale di sessioni (come in analisi_clustering)
-Alternativa: R,F e M con F = numero medio di sessioni per mese di iscrizione

Le due configurazioni sono confrontate per silhouette, ARI e caratteristiche dei gruppi
Lo script non modifica il modello, i file di output già esistenti ne la dashboard. 
Usa le stesse funzioni di analisi_clustering e salva i risultati in file nuovi

uso: python confronto_anzianita.py (dopo genera_dati.py)
"""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from analisi_clustering import (
    FILE_CLIENTI, FILE_SEGMENTI, CARTELLA_OUTPUT, SEED, K_SCELTO, carica_dati,
    sostituisci_mancanti, standardizza, confronta_k, valida_cluster,
)

DATA_RIFERIMENTO = pd.Timestamp("2026-06-30") #fine della finestra di osservazione
GIORNI_PER_MESE = 365/12
CONFIGURAZIONI = {
    "originale" : ["giorni_ultima_sessione", "num_sessioni", "importo_medio"],
    "alternativa" : ["giorni_ultima_sessione", "sessioni_mese", "importo_medio"],
}

def aggiungi_sessioni_mese(clienti):
    """calcola i mesi di iscrizione (dalla data di iscrizione alla fine della finestra di osservazione 
    30/06/2026) e il numero medio di sessioni per mese di iscrizione"""
    clienti = clienti.copy()
    giorni = (DATA_RIFERIMENTO - clienti["data_iscrizione"]).dt.days
    clienti["mesi_iscrizione"] = giorni / GIORNI_PER_MESE
    clienti["sessioni_mese"] = clienti["num_sessioni"] / clienti["mesi_iscrizione"]
    return clienti

def addestra(clienti,colonne):
    """Standardizza le colonne scelte, addestra K-Means con k = 4 e aggiunge la colonna cluster.
    Restituisce poi i clienti con cluster, silhouette e matrice standardizzata"""
    X_std, _ = standardizza(clienti[colonne])
    modello = KMeans(n_clusters=K_SCELTO, random_state=SEED, n_init=10)
    clienti = clienti.copy()
    clienti["cluster"] = modello.fit_predict(X_std)
    return clienti, silhouette_score(X_std, clienti["cluster"]), X_std

def profili_gruppi(clienti, segmenti):
    """Profilo medio di ogni cluster, con il segmento vero prevalente, usato per il confronto"""
    unione = clienti.merge(segmenti, on="id_cliente")
    profili = unione.groupby("cluster").agg(
        numerosita = ("id_cliente", "count"),
        R_media_giorni = ("giorni_ultima_sessione", "mean"),
        F_media_sessioni = ("num_sessioni", "mean"),
        F_media_sessioni_mese = ("sessioni_mese", "mean"),
        M_media_euro = ("importo_medio", "mean"),
        mesi_iscrizione_medi = ("mesi_iscrizione", "mean"),
        fatturato = ("importo_totale", "sum"),
        segmento_prevalente = ("segmento", lambda s: s.mode()[0]),
    )
    profili["quota_fatturato"] = profili["fatturato"] / profili["fatturato"].sum() * 100
    return profili.round(2).reset_index()

def fuori_posto(clienti, segmenti, profili):
    """Clienti il cui segmento vero è diverso dal segmento prevalente del loro cluster"""
    unione = clienti.merge(segmenti, on="id_cliente")
    prevalente = profili.set_index("cluster")["segmento_prevalente"]
    diversi = unione["segmento"] != unione["cluster"].map(prevalente)
    colonne = ["id_cliente", "segmento", "cluster", "data_iscrizione", "mesi_iscrizione",
               "giorni_ultima_sessione", "num_sessioni", "sessioni_mese", "importo_medio"]
    spostati = unione.loc[diversi, colonne].copy()
    spostati["data_iscrizione"] = spostati["data_iscrizione"].dt.date  # solo la data, senza l'ora
    return spostati.round(2)

def main():
    clienti = carica_dati(FILE_CLIENTI).drop_duplicates()
    clienti, _ = sostituisci_mancanti(clienti)
    clienti = aggiungi_sessioni_mese(clienti)
    segmenti = pd.read_csv(FILE_SEGMENTI)
    print("Mesi di iscrizione: minimo", round(clienti["mesi_iscrizione"].min(), 2),
          "- massimo", round(clienti["mesi_iscrizione"].max(), 2))

    CARTELLA_OUTPUT.mkdir(exist_ok=True)
    metriche, silhouette_per_k, elenco_fuori_posto = [], [], []
    for nome, colonne in CONFIGURAZIONI.items():
        con_cluster, silhouette, X_std = addestra(clienti, colonne)
        tabella, ari = valida_cluster(con_cluster, FILE_SEGMENTI)
        profili = profili_gruppi(con_cluster, segmenti)
        spostati = fuori_posto(con_cluster, segmenti, profili)

        print(f"\n=== Configurazione {nome}: {colonne}")
        print(f"Silhouette: {silhouette:.3f} - ARI: {ari:.3f} - clienti fuori posto: {len(spostati)}")
        print("Tabella incrociata cluster x segmento vero:")
        print(tabella)
        print("Profili dei gruppi:")
        print(profili.to_string(index=False))
        print("Clienti fuori posto:")
        print(spostati.to_string(index=False))

        metriche.append({"configurazione": nome, "k": K_SCELTO, "silhouette": round(silhouette, 3),
                         "ARI": round(ari, 3), "fuori_posto": len(spostati)})
        per_k = confronta_k(X_std)
        silhouette_per_k.append(per_k.assign(configurazione=nome))
        elenco_fuori_posto.append(spostati.assign(configurazione=nome))
        profili.to_csv(CARTELLA_OUTPUT / f"anzianita_profili_{nome}.csv", index=False)
        tabella.to_csv(CARTELLA_OUTPUT / f"anzianita_validazione_{nome}.csv")

    metriche = pd.DataFrame(metriche)
    silhouette_per_k = pd.concat(silhouette_per_k)
    print("\n=== Confronto finale")
    print(metriche.to_string(index=False))
    print("Silhouette per k (solo come riferimento; il confronto usa k = 4):")
    print(silhouette_per_k.pivot(index="k", columns="configurazione", values="silhouette").round(3))

    metriche.to_csv(CARTELLA_OUTPUT / "anzianita_confronto.csv", index=False)
    silhouette_per_k.round(3).to_csv(CARTELLA_OUTPUT / "anzianita_silhouette_per_k.csv", index=False)
    pd.concat(elenco_fuori_posto).to_csv(CARTELLA_OUTPUT / "anzianita_fuori_posto.csv", index=False)
    print("Risultati salvati in", CARTELLA_OUTPUT)


if __name__ == "__main__":
    main()
