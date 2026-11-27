from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('evaluasi/', views.evaluasi, name='evaluasi'),
    path('hapus/<int:pk>/', views.hapus_riwayat, name='hapus_riwayat'),
]