# Segmentazione dei clienti di AllenaOra

Il progetto riguarda un prototipo di segmentazione automatica della clientela, con Machine Learning non supervisionato.
I clienti vengono raggruppati con l'algoritmo K-Means in base alle tre variabili del modello scelto.
Il modello scelto è RFM: recency (giorni dall'ultima sessione), frequency (numero totale di sessioni) e monetary (importo medio per sessione).
I gruppi si esplorano in una dashboard come richiesto dalla traccia.

# Scenario

AllenaOra è una startup fittizia di personal training.
Questo nome non è in uso né su App Store né su Play Store.
I clienti pagano ogni singola sessione, senza abbonamento.
I dati sono simulati: ho ipotizzato 500 clienti sotto osservazione per un anno, dal 1° luglio 2025 al 30 giugno 2026.
Il dataset è generato a partire da quattro segmenti di clienti, che ho ipotizzato sulle abitudini tipiche del fitness:

- Costanti;
- Prova costume;
- Occasionali;
- Ripartenze mancate (chi si iscrive a settembre o a gennaio e si allena solo per poche settimane).

# Requisiti

- Python 3.14 (progetto realizzato con Python 3.14.8 su macOS)
- Git

# Installazione

```
git clone https://github.com/Dawid033/allenaora_segmentazione.git
cd allenaora_segmentazione
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Su Windows usare `python` al posto di `python3`.

# Esecuzione

Con l'ambiente virtuale attivo, eseguire questi tre comandi nell'ordine indicato:

```
python genera_dati.py
python analisi_clustering.py
streamlit run dashboard.py
```

- Il primo comando genera il dataset simulato e lo salva in `data/`.
- Il secondo comando prepara i dati, sceglie il numero di cluster, addestra K-Means, calcola i profili, valida il risultato e salva i risultati in `output/`.
- Il terzo comando apre la dashboard nel browser all'indirizzo http://localhost:8501.

L'ordine dei comandi è importante, perché la dashboard legge `output/modello.joblib`, che non è incluso nel repository e viene creato da `analisi_clustering.py`. Se la dashboard viene avviata prima dell'analisi, mostra un messaggio di errore che invita a eseguire `python analisi_clustering.py`.

I CSV di `data/` e di `output/` sono già presenti nel repository.
Rieseguire i primi due script permette di verificarne la riproducibilità, garantita dal seed fisso e dalle versioni fissate delle librerie.

## Confronto sull'anzianità di iscrizione (facoltativo)

Il comando seguente è stato aggiunto dopo la revisione dell'elaborato, su richiesta del docente, per valutare l'effetto dell'anzianità di iscrizione sulla segmentazione. Non è necessario per il funzionamento del prototipo e si può eseguire dopo `genera_dati.py`:

```
python confronto_anzianita.py
```

Lo script confronta il modello originale con una configurazione alternativa, sempre con k = 4, in cui il numero totale di sessioni (F) è sostituito dal numero medio di sessioni per mese di iscrizione.
Per entrambe le configurazioni riporta silhouette, ARI, profili dei gruppi e clienti assegnati a un gruppo diverso dal loro segmento.
Non modifica il modello, la dashboard né gli altri file di output: salva i risultati in file nuovi, con prefisso `anzianita_`.

# File prodotti

| File | Contenuto |
|---|---|
| `data/clienti.csv` | Dataset dei 500 clienti |
| `data/segmenti_veri.csv` | Segmento vero di ogni cliente, usato solo per la validazione |
| `output/confronto_k.csv` | Inerzia e silhouette per k da 2 a 8 |
| `output/grafico_gomito.png` | Grafico del metodo del gomito |
| `output/grafico_silhouette.png` | Grafico della silhouette media |
| `output/clienti_con_cluster.csv` | Clienti con il rispettivo cluster assegnato |
| `output/profili_cluster.csv` | Profilo, nome e azione di marketing ipotizzata per ogni cluster |
| `output/validazione.csv` | Tabella incrociata cluster x segmento vero e ARI |
| `output/modello.joblib` | Scaler e modello K-Means usati dalla dashboard |

# File prodotti dal confronto sull'anzianità (facoltativo)

Questi file sono creati solo da `confronto_anzianita.py` e non sono usati dalla dashboard.

| File | Contenuto |
|---|---|
| `output/anzianita_confronto.csv` | Silhouette, ARI e clienti fuori posto delle due configurazioni |
| `output/anzianita_silhouette_per_k.csv` | Inerzia e silhouette per k da 2 a 8 nelle due configurazioni |
| `output/anzianita_profili_originale.csv` | Profili dei gruppi con F = numero totale di sessioni |
| `output/anzianita_profili_alternativa.csv` | Profili dei gruppi con F = sessioni per mese di iscrizione |
| `output/anzianita_validazione_originale.csv` | Tabella incrociata cluster x segmento vero, configurazione originale |
| `output/anzianita_validazione_alternativa.csv` | Tabella incrociata cluster x segmento vero, configurazione alternativa |
| `output/anzianita_fuori_posto.csv` | Clienti assegnati a un gruppo diverso dal loro segmento, per configurazione |

# Parametri modificabili
Cambiando un parametro, K-Means può numerare i gruppi in modo diverso. In questo caso l'analisi si ferma con un messaggio: vanno aggiornati NOMI_CLUSTER, AZIONI_CLUSTER e le condizioni di controlla_nomi, leggendo i centroidi stampati a schermo.

| Costante | File | Valore assegnato | Significato |
|---|---|---|---|
| `SEED` | `genera_dati.py` e `analisi_clustering.py` | 42 | Seme dei numeri casuali (usato anche dal confronto) |
| `N_CLIENTI` | `genera_dati.py` | 500 | Numero di clienti simulati |
| `DATA_RIFERIMENTO` | `genera_dati.py` e `confronto_anzianita.py` | 30/06/2026 | Fine della finestra di osservazione (va modificata in entrambi i file) |
| `QUOTA_MANCANTI` | `genera_dati.py` | 0,025 | Probabilità che una cella sia vuota |
| `K_SCELTO` | `analisi_clustering.py` | 4 | Numero di cluster del modello finale (usato anche dal confronto) |

# Struttura della cartella

```
allenaora_segmentazione/
|-- genera_dati.py
|-- analisi_clustering.py
|-- dashboard.py
|-- confronto_anzianita.py
|-- requirements.txt
|-- README.md
|-- data/
|-- output/
```

# Tempi di esecuzione

- Installazione delle librerie e creazione dell'ambiente virtuale: qualche minuto
- Generatore e analisi: pochi secondi
- Confronto sull'anzianità: circa un secondo
