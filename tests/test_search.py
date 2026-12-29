from fastapi.testclient import TestClient

import main


def fake_user():
    return {
        "id": 1,
        "organization_id": 1,
        "email": "test@example.com",
        "role": "employee",
    }


def test_search_requires_authentication(monkeypatch):
    monkeypatch.setattr(
        main.app,
        "dependency_overrides",
        {},
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/search",
            json={"query": "leave policy"},
        )

    assert response.status_code in (401, 403)


def test_search_returns_empty_results(monkeypatch):
    main.app.dependency_overrides[
        main.get_current_user
    ] = fake_user

    monkeypatch.setattr(
        main,
        "search_authorized_chunks",
        lambda query, current_user, top_k: [],
    )

    try:
        with TestClient(main.app) as client:
            response = client.post(
                "/search",
                json={"query": "leave policy"},
            )

        assert response.status_code == 200

        data = response.json()

        assert data["query"] == "leave policy"
        assert data["results"] == []
        assert data["total_results"] == 0

    finally:
        main.app.dependency_overrides.pop(
            main.get_current_user,
            None,
        )


def test_search_rejects_empty_query():
    main.app.dependency_overrides[
        main.get_current_user
    ] = fake_user

    try:
        with TestClient(main.app) as client:
            response = client.post(
                "/search",
                json={"query": ""},
            )

        assert response.status_code == 422

    finally:
        main.app.dependency_overrides.pop(
            main.get_current_user,
            None,
        )


def test_search_rejects_whitespace_query():
    main.app.dependency_overrides[
        main.get_current_user
    ] = fake_user

    try:
        with TestClient(main.app) as client:
            response = client.post(
                "/search",
                json={"query": "   "},
            )

        assert response.status_code == 422

    finally:
        main.app.dependency_overrides.pop(
            main.get_current_user,
            None,
        )


def test_search_rejects_top_k_zero():
    main.app.dependency_overrides[
        main.get_current_user
    ] = fake_user

    try:
        with TestClient(main.app) as client:
            response = client.post(
                "/search",
                json={
                    "query": "leave policy",
                    "top_k": 0,
                },
            )

        assert response.status_code == 422

    finally:
        main.app.dependency_overrides.pop(
            main.get_current_user,
            None,
        )


def test_search_rejects_top_k_above_limit():
    main.app.dependency_overrides[
        main.get_current_user
    ] = fake_user

    try:
        with TestClient(main.app) as client:
            response = client.post(
                "/search",
                json={
                    "query": "leave policy",
                    "top_k": 11,
                },
            )

        assert response.status_code == 422

    finally:
        main.app.dependency_overrides.pop(
            main.get_current_user,
            None,
        )


def test_search_rejects_query_above_max_length():
    main.app.dependency_overrides[
        main.get_current_user
    ] = fake_user

    try:
        with TestClient(main.app) as client:
            response = client.post(
                "/search",
                json={"query": "a" * 1001},
            )

        assert response.status_code == 422

    finally:
        main.app.dependency_overrides.pop(
            main.get_current_user,
            None,
        )


def test_search_passes_current_user_and_top_k(
    monkeypatch,
):
    main.app.dependency_overrides[
        main.get_current_user
    ] = fake_user

    captured = {}

    def mock_search(query, current_user, top_k):
        captured["query"] = query
        captured["current_user"] = current_user
        captured["top_k"] = top_k

        return []

    monkeypatch.setattr(
        main,
        "search_authorized_chunks",
        mock_search,
    )

    try:
        with TestClient(main.app) as client:
            response = client.post(
                "/search",
                json={
                    "query": "  leave policy  ",
                    "top_k": 5,
                },
            )

        assert response.status_code == 200

        assert captured["query"] == "leave policy"
        assert captured["current_user"]["id"] == 1
        assert (
            captured["current_user"]["organization_id"]
            == 1
        )
        assert captured["top_k"] == 5

    finally:
        main.app.dependency_overrides.pop(
            main.get_current_user,
            None,
        )