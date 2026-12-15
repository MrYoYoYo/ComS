from fastapi import FastAPI

app = FastAPI(title="ComS")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
