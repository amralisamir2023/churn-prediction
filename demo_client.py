import httpx

BASE_URL = "http://127.0.0.1:8000"

VALID_CUSTOMER = {
    "gender": "female",
    "seniorcitizen": 0,
    "partner": "yes",
    "dependents": "no",
    "phoneservice": "no",
    "multiplelines": "no_phone_service",
    "internetservice": "dsl",
    "onlinesecurity": "no",
    "onlinebackup": "no",
    "deviceprotection": "no",
    "techsupport": "no",
    "streamingtv": "no",
    "streamingmovies": "no",
    "contract": "month-to-month",
    "paperlessbilling": "yes",
    "paymentmethod": "electronic_check",
    "tenure": 1,
    "monthlycharges": 24.8,
    "totalcharges": 24.8,
}


def main() -> None:
    print("1) Checking /health ...")
    health = httpx.get(f"{BASE_URL}/health", timeout=5.0)
    print("   Status:", health.status_code, "Body:", health.json())

    print("\n2) Sending VALID customer to /predict ...")
    valid_resp = httpx.post(f"{BASE_URL}/predict", json=VALID_CUSTOMER, timeout=5.0)
    print("   Status:", valid_resp.status_code, "Body:", valid_resp.json())

    print("\n3) Sending INVALID customer to /predict (contract='monthly', tenure=-5) ...")
    invalid_customer = {**VALID_CUSTOMER, "contract": "monthly", "tenure": -5}
    invalid_resp = httpx.post(f"{BASE_URL}/predict", json=invalid_customer, timeout=5.0)
    print("   Status:", invalid_resp.status_code, "Body:", invalid_resp.json())


if __name__ == "__main__":
    main()
