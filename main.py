from fastapi import FastAPI
from genre_classification.handlers import router

app = FastAPI()
app.include_router(router)

def main():
    print("Hello from music-genre-detecting!")


if __name__ == "__main__":
    main()
