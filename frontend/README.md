# CardioAgent UI

Interface Angular de démonstration pour envoyer un fichier WAV et une question facultative à l’orchestrateur, puis afficher le rapport CNN + RAG + LLM.

## Démarrage

Depuis la racine du dépôt, démarrez l’orchestrateur et ses services Docker :

```powershell
docker compose up -d --build agent-orchestrator
```

Dans un autre terminal :

```powershell
cd frontend
npm install
npm start
```

Ouvrez ensuite [http://localhost:4200](http://localhost:4200). L’API utilisée est `http://localhost:8002/analyze`. La question du client est facultative et limitée à 400 caractères.

L’interface accepte les fichiers WAV jusqu’à 10 Mo. Le RAG nécessite un accès Qdrant Cloud valide, configuré dans le fichier `.env` à la racine.
///////////////////////////////////////////
docker compose up -d
Bonjour, j’ai enregistré les bruits de mon cœur avec un stéthoscope. Est-ce que cet enregistrement semble normal ou anormal ? Pouvez-vous m’expliquer le résultat et me dire si je devrais consulter un médecin ?

