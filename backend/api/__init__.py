"""
Routers package: expose FastAPI router modules for inclusion in the app.

Keep the module objects (not the router instances) so callers can access
their ``router`` attributes as usual: ``app.include_router(users.router)``.
"""

from . import users, games, predictions

__all__ = ["users", "games", "predictions"]
