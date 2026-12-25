# JWT authentication for the REST API

The browser UI keeps its normal session login. The token API lives under `/api/v1`.

## Setup
1. `python -m pip install -r requirements.txt`
2. Generate a secret: `python -c "import secrets; print(secrets.token_hex(32))"`
3. Put it in `.env`: `JWT_SECRET_KEY=<secret>` (32+ characters). Without it the API returns 503.
4. Optional: `JWT_ACCESS_SECONDS=900`, `JWT_REFRESH_SECONDS=604800`.

## Endpoints
| Method | Path | Access |
|---|---|---|
| POST | /api/v1/auth/token | username + password |
| POST | /api/v1/auth/refresh | refresh_token (single use) |
| POST | /api/v1/auth/logout | refresh_token |
| GET | /api/v1/me | any valid access token |
| GET | /api/v1/tickets | any valid access token |
| GET | /api/v1/tickets/<id> | any valid access token |

## Behaviour
- Access tokens last 15 minutes and stay valid until they expire, even after logout.
- Refresh tokens work once. Reusing one revokes all of that user's refresh tokens.
- Role and active status are read from the database on every request.
- Deactivating an operator revokes their refresh tokens.
- Use HTTPS in production.

## Adding protection to a new endpoint
    from jwt_auth import jwt_required

    @api_v1.post("/something")
    @jwt_required("Admin", "Operator")   # no roles = any signed-in user
    def something(): ...
