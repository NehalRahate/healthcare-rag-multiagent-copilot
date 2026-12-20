from django.urls import path

from . import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("api/predict/", views.api_predict, name="api_predict"),
    path("api/codes/", views.api_search_codes, name="api_search_codes"),
    path("api/submit/", views.api_submit, name="api_submit"),
    path("api/stats/", views.api_stats, name="api_stats"),
]
