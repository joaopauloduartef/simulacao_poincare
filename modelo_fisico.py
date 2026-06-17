import numpy as np

class SistemaDinamico:
    """
    Classe que encapsula a física do sistema hamiltoniano sob o potencial 
    de uma massa central e de um anel gravitacional massivo.
    """
    def __init__(self):
        self.PI = np.pi
        self.RAIO = 1.0
        self.PREC = 1e-8
        self.M = 0.0
        self.MM = 0.0
        self.MA = 0.0

    def calcular_elitica(self, y):
        """Calcula as integrais elípticas completas usando o algoritmo AGM."""
        rho1 = np.sqrt((y[0] - self.RAIO)**2 + y[1]**2)
        rho2 = np.sqrt((y[0] + self.RAIO)**2 + y[1]**2)
        km = np.sqrt((rho2**2 - rho1**2) / (rho2**2))

        a = 1.0
        b = np.sqrt(1.0 - km**2)
        c = 0.0
        sc = 0.0

        for n in range(1, 101):
            a1 = 0.5 * (a + b)
            b1 = np.sqrt(a * b)
            c1 = 0.5 * (a - b)
            denominador = abs(a1) + abs(b1) + abs(c1)

            if denominador > 0:
                erro = (abs(a1 - a) + abs(b1 - b) + abs(c1 - c)) / denominador
                if erro < self.PREC:
                    a = a1
                    break

            a = a1
            b = b1
            c = c1
            sc += (2**n) * a * c

        k_integral = self.PI / (2.0 * a)
        ek = k_integral * (1.0 - sc)
        dk = ek / (km * (1.0 - km**2)) - k_integral / km

        return k_integral, dk, rho1, rho2, km

    def derivadas(self, t, y):
        """Define as equações diferenciais ordinárias (ODEs) de movimento."""
        y1, y2, y3, y4 = y[0], y[1], y[2], y[3]
        K, DK, rho1, rho2, km = self.calcular_elitica(y)

        dy = np.zeros_like(y)
        dy[0] = y3
        dy[1] = y4

        termo_momento = (self.MA**2) / (y1**3)
        termo_anel_1 = (2.0 * self.M * DK / (self.PI * rho2**2)) * \
                       ((self.RAIO / np.sqrt(self.RAIO * y1)) - \
                       ((2.0 * np.sqrt(y1 * self.RAIO) * (y1 + self.RAIO)) / (rho2**2)))
        termo_anel_2 = (2.0 * self.M * (y1 + self.RAIO) * K) / (self.PI * rho2**3)
        termo_central_1 = (self.MM * y1) / ((y1**2 + y2**2)**1.5)

        dy[2] = termo_momento + termo_anel_1 - termo_anel_2 - termo_central_1

        termo_anel_y2 = (2.0 * self.M * y2) / (self.PI * rho2**3) * \
                        (K + DK * 2.0 * np.sqrt(y1 * self.RAIO) / rho2)
        termo_central_2 = (self.MM * y2) / ((y1**2 + y2**2)**1.5)

        dy[3] = -termo_anel_y2 - termo_central_2

        return dy

    def calcular_energia(self, y):
        """Calcula a energia total do sistema para monitoramento da estabilidade."""
        y1, y2, y3, y4 = y[0], y[1], y[2], y[3]
        K, DK, rho1, rho2, km = self.calcular_elitica(y)

        energia_cinetica = 0.5 * (y3**2 + y4**2)
        energia_potencial_momento = (self.MA**2) / (2.0 * y1**2)
        energia_potencial_anel = ((2.0 * self.M) / (self.PI * rho2)) * K
        energia_potencial_central = self.MM / np.sqrt(y1**2 + y2**2)

        return energia_cinetica + energia_potencial_momento - energia_potencial_anel - energia_potencial_central