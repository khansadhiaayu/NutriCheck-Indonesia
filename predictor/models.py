from django.db import models


class RiwayatPrediksi(models.Model):
    nama_makanan = models.CharField(max_length=120)
    calories = models.FloatField()
    proteins = models.FloatField()
    fat = models.FloatField()
    carbohydrate = models.FloatField()
    hasil_kategori = models.CharField(max_length=80)
    is_padat_energi = models.BooleanField(default=False)
    probabilitas = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.nama_makanan} - {self.hasil_kategori}"