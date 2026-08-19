from fastapi import (
    FastAPI,
    Request,
    Form
)


from fastapi.templating import Jinja2Templates


from fastapi.responses import JSONResponse


from fastapi.exceptions import RequestValidationError


from joblib import load


from slowapi import Limiter, _rate_limit_exceeded_handler


from slowapi.util import get_remote_address


from slowapi.errors import RateLimitExceeded


import numpy as np




# ==================================================
# 1. Create FastAPI Application
# ==================================================


app = FastAPI(
    title="Diabetes Prediction API",
    description="A basic machine learning API for diabetes prediction",
    version="1.0.0"
)




# ==================================================
# 2. Rate Limiting
# ==================================================


limiter = Limiter(
    key_func=get_remote_address
)


app.state.limiter = limiter


app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler
)




# ==================================================
# 3. Templates
# ==================================================


templates = Jinja2Templates(
    directory="templates"
)




# ==================================================
# 4. Load Trained Model
# ==================================================


try:


    model = load("model.pkl")


    print("Model loaded successfully!")


except Exception as e:


    print("Error loading model:", e)


    model = None




# ==================================================
# 5. Home Page
# ==================================================


@app.get("/")
async def read_root(request: Request):


    return templates.TemplateResponse(
        "index.html",
        {
            "request": request
        }
    )




# ==================================================
# 6. Validation Error Handler
# ==================================================


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):


    return JSONResponse(
        status_code=422,
        content={
            "error": "Invalid input data.",
            "details": exc.errors()
        }
    )




# ==================================================
# 7. Prediction Endpoint
# ==================================================


@app.post("/predict")
@limiter.limit("10/minute")
async def predict(
    request: Request,
    pregnancies: int = Form(...),
    glucose: float = Form(...),
    bloodPressure: float = Form(...),
    skinThickness: float = Form(...),
    insulin: float = Form(...),
    bmi: float = Form(...),
    diabetesPedigreeFunction: float = Form(...),
    age: int = Form(...)
):


    if model is None:


        return JSONResponse(
            status_code=500,
            content={
                "error": "Model is not loaded. Please train the model first."
            }
        )


    try:


        values = [
            pregnancies,
            glucose,
            bloodPressure,
            skinThickness,
            insulin,
            bmi,
            diabetesPedigreeFunction,
            age
        ]


        for value in values:


            if value < 0:


                return JSONResponse(
                    status_code=400,
                    content={
                        "error": "Negative values are not allowed."
                    }
                )


        features = np.array([values])


        prediction = model.predict(features)[0]


        probability = model.predict_proba(features)[0][1]


        result = "Diabetic" if prediction == 1 else "Not Diabetic"


        return JSONResponse(
            status_code=200,
            content={
                "prediction": result,
                "probability": round(float(probability), 4)
            }
        )


    except Exception as e:


        return JSONResponse(
            status_code=500,
            content={
                "error": "Prediction failed.",
                "details": str(e)
            }
        )
