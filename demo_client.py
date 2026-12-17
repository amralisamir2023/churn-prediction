import httpx

BASE_URL = "http://127.0.0.1:8000"

VALID_EMPLOYEE = {
  "businesstravel": "travel_frequently",
  "department": "sales",
  "educationfield": "marketing",
  "gender": "male",
  "jobrole": "sales_representative",
  "maritalstatus": "single",
  "overtime": "yes",
  "age": 29,
  "distancefromhome": 10,
  "joblevel": 1,
  "monthlyincome": 2400,
  "numcompaniesworked": 3,
  "stockoptionlevel": 0,
  "totalworkingyears": 5,
  "yearsatcompany": 1,
  "yearssincelastpromotion": 0,
  "environmentsatisfaction": 2,
  "jobsatisfaction": 2,
  "worklifebalance": 2
}


def main() -> None:
    print("1) Checking /health ...")
    health = httpx.get(f"{BASE_URL}/health", timeout=5.0)
    print("   Status:", health.status_code, "Body:", health.json())

    print("\n2) Sending VALID employee to /predict ...")
    valid_resp = httpx.post(f"{BASE_URL}/predict", json=VALID_EMPLOYEE, timeout=5.0)
    print("   Status:", valid_resp.status_code, "Body:", valid_resp.json())

    print("\n3) Sending INVALID employee to /predict (businesstravel='sometimes', age=-5) ...")
    invalid_employee = {**VALID_EMPLOYEE, "businesstravel": "sometimes", "age": -5}
    invalid_resp = httpx.post(f"{BASE_URL}/predict", json=invalid_employee, timeout=5.0)
    print("   Status:", invalid_resp.status_code, "Body:", invalid_resp.json())


if __name__ == "__main__":
    main()
