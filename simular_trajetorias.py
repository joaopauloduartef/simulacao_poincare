import os
import datetime
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
# Importa a classe do outro arquivo
from modelo_fisico import SistemaDinamico

def rodar_simulacao():
    sistema = SistemaDinamico()

    # Configuração dos parâmetros físicos
    sistema.M = 1.0
    sistema.MM = 0.5
    sistema.MA = 0.5
    sistema.PREC = 1e-16
    sistema.RAIO = 1.0

    # Configurações da partícula e tempo
    y3_inicial = 1.2
    EE = -0.3
    t_span = (0, 7000)
    y2_inicial = 0.050

    valores_y1 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2.1, 2.5, 2.6]
    todos_pontos = []

    # Cria diretório para os dados se não existir
    os.makedirs('data', exist_ok=True)

    for y1_inicial in valores_y1:
        print(f"\nRodando simulação para y1 = {y1_inicial}...")

        y_temp = [y1_inicial, y2_inicial, y3_inicial, 0.0]
        K, DK, rho1, rho2, km = sistema.calcular_elitica(y_temp)

        argumento = (EE - (sistema.MA**2)/(2.0 * y1_inicial**2) +
                     2.0 * sistema.M / (sistema.PI * rho2) * K -
                     (y3_inicial**2)*0.50 +
                     (sistema.MM / np.sqrt(y1_inicial**2 + y2_inicial**2))) * 2.0

        if argumento < 0:
            print(f"  y1={y1_inicial} inválido para EE={EE}, pulando...")
            continue

        y4_inicial = np.sqrt(argumento)
        y0 = [y1_inicial, y2_inicial, y3_inicial, y4_inicial]

        def cruzamento_poincare(t, y):
            return y[1]
        cruzamento_poincare.direction = 1

        solucao = solve_ivp(
            fun=sistema.derivadas,
            t_span=t_span,
            y0=y0,
            method='DOP853',
            events=cruzamento_poincare,
            rtol=1e-14,
            atol=1e-14
        )

        if solucao.success:
            print("  Integração concluída com sucesso!")
            E0 = sistema.calcular_energia(y0)
            E_final = sistema.calcular_energia(solucao.y[:, -1])
            print(f"  Erro relativo de energia: {abs((E_final - E0) / E0):.2e}")

            cruzamentos = solucao.y_events[0]
            print(f"  Cruzamentos registrados: {len(cruzamentos)}")

            if len(cruzamentos) > 0:
                y1_pontos = cruzamentos[:, 0]
                y3_pontos = cruzamentos[:, 2]
                todos_pontos.append((y1_pontos, y3_pontos, y1_inicial))

                # Salva os arquivos dentro da pasta data/
                agora = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                nome_arquivo = f'data/SEC1_y1_{y1_inicial}_{agora}.out'
                np.column_stack((y1_pontos, y3_pontos))
                np.savetxt(nome_arquivo, np.column_stack((y1_pontos, y3_pontos)), fmt='%.8e', delimiter='    ')

    # --- Bloco de Geração do Gráfico ---
    if todos_pontos:
        plt.figure(figsize=(10, 7))
        for y1_pontos, y3_pontos, label in todos_pontos:
            plt.scatter(y1_pontos, y3_pontos, s=5, alpha=0.7, label=f'y1={label}')

        plt.title('Seção de Poincaré — Múltiplos Valores de y1')
        plt.xlabel('Posição radial (y1)')
        plt.ylabel('Velocidade radial (y3)')
        plt.legend(loc='upper right', markerscale=3)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    rodar_simulacao()