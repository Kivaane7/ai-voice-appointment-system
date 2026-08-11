# PostgreSQL and Alembic workflow

This phase uses PostgreSQL for structured application records and Alembic for every schema change. It does not use SQLite, pgvector, or `Base.metadata.create_all()`.

## Local database preparation

Use pgAdmin or `psql` with your local PostgreSQL administrator account to create a dedicated role and databases. Choose private local passwords; do not paste them into chat or commit them.

```sql
CREATE ROLE ai_appointment_user WITH LOGIN PASSWORD 'choose_a_private_password';
CREATE DATABASE ai_appointment OWNER ai_appointment_user;
CREATE DATABASE ai_appointment_test OWNER ai_appointment_user;
```

Copy `.env.example` to the ignored `.env` and update `DATABASE_URL` there only:

```dotenv
DATABASE_URL=postgresql+psycopg://ai_appointment_user:your_private_password@localhost:5432/ai_appointment
TEST_DATABASE_URL=postgresql+psycopg://ai_appointment_user:your_private_password@localhost:5432/ai_appointment_test
```

## Apply and inspect migrations

```powershell
alembic history
alembic current
alembic upgrade head
alembic downgrade -1
alembic upgrade head
```

Preview PostgreSQL SQL without changing a database:

```powershell
alembic upgrade head --sql
```

## Required workflow for future model changes

1. Change the SQLAlchemy model.
2. Generate a candidate migration with `alembic revision --autogenerate`.
3. Open and manually review the generated migration.
4. Correct table order, types, constraints, indexes, defaults, and downgrade order.
5. Inspect offline SQL.
6. Test upgrade, downgrade, and upgrade again against the dedicated test database.
7. Commit the model and its reviewed migration together.

Application startup must never create or alter tables automatically.

## Live migration integration test

The integration test refuses to operate unless the target database name ends in `_test`.

After `TEST_DATABASE_URL` is configured in the ignored `.env`, run `pytest -m integration`. Never put either real URL in `.env.example`.
