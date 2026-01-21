"""Point d'entrée principal de l'application RAG Documentation API

Pour lancer l'application:
    uvicorn app:app --reload
"""

from src.api.app import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
