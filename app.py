import streamlit as st

from api import call_endpoint, extract_aml_output
from config import DEFAULT_URL, DEFAULTS

st.set_page_config(page_title="Predicción de Hipertensión", layout="centered")
st.title("Predicción de Hipertensión")

# ── Configuración ────────────────────────────────────────────────────────────

with st.expander("Configuración", expanded=True):
    url = st.text_input("REST endpoint (/score)", value=DEFAULT_URL).strip()
    api_key = st.text_input("API key (Bearer)", type="password").strip()
    timeout = st.number_input("Timeout (s)", min_value=1, max_value=60, value=20)

# ── Formulario ───────────────────────────────────────────────────────────────

st.subheader("Formulario de entrada")

with st.form("form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        sexo = st.selectbox("sexo", [1, 2], index=0 if DEFAULTS["sexo"] == 1 else 1)
        edad = st.number_input("edad", min_value=0, max_value=120, value=int(DEFAULTS["edad"]))
        temperatura_ambiente = st.number_input("temperatura_ambiente", value=float(DEFAULTS["temperatura_ambiente"]))

    with c2:
        peso = st.number_input("peso", value=float(DEFAULTS["peso"]))
        estatura = st.number_input("estatura", value=float(DEFAULTS["estatura"]))
        tension_arterial = st.number_input("tension_arterial", value=float(DEFAULTS["tension_arterial"]))

    with c3:
        sueno_horas = st.number_input("sueno_horas", min_value=0.0, max_value=24.0, value=float(DEFAULTS["sueno_horas"]))
        masa_corporal = st.number_input("masa_corporal", value=float(DEFAULTS["masa_corporal"]))
        actividad_total = st.number_input("actividad_total", value=float(DEFAULTS["actividad_total"]))

    st.markdown("### Laboratorio")
    l1, l2, l3 = st.columns(3)

    with l1:
        concentracion_hemoglobina = st.number_input("concentracion_hemoglobina", value=float(DEFAULTS["concentracion_hemoglobina"]))
        valor_acido_urico = st.number_input("valor_acido_urico", value=float(DEFAULTS["valor_acido_urico"]))
        valor_albumina = st.number_input("valor_albumina", value=float(DEFAULTS["valor_albumina"]))
        valor_creatina = st.number_input("valor_creatina", value=float(DEFAULTS["valor_creatina"]))

    with l2:
        resultado_glucosa = st.number_input("resultado_glucosa", value=float(DEFAULTS["resultado_glucosa"]))
        valor_insulina = st.number_input("valor_insulina", value=float(DEFAULTS["valor_insulina"]))
        resultado_glucosa_promedio = st.number_input("resultado_glucosa_promedio", value=float(DEFAULTS["resultado_glucosa_promedio"]))
        valor_hemoglobina_glucosilada = st.number_input("valor_hemoglobina_glucosilada", value=float(DEFAULTS["valor_hemoglobina_glucosilada"]))

    with l3:
        valor_colesterol_hdl = st.number_input("valor_colesterol_hdl", value=float(DEFAULTS["valor_colesterol_hdl"]))
        valor_colesterol_ldl = st.number_input("valor_colesterol_ldl", value=float(DEFAULTS["valor_colesterol_ldl"]))
        valor_colesterol_total = st.number_input("valor_colesterol_total", value=float(DEFAULTS["valor_colesterol_total"]))
        valor_trigliceridos = st.number_input("valor_trigliceridos", value=float(DEFAULTS["valor_trigliceridos"]))

    st.markdown("### Otros")
    o1, o2, o3 = st.columns(3)

    with o1:
        valor_ferritina = st.number_input("valor_ferritina", value=float(DEFAULTS["valor_ferritina"]))
        valor_folato = st.number_input("valor_folato", value=float(DEFAULTS["valor_folato"]))
        valor_homocisteina = st.number_input("valor_homocisteina", value=float(DEFAULTS["valor_homocisteina"]))

    with o2:
        valor_proteinac_reactiva = st.number_input("valor_proteinac_reactiva", value=float(DEFAULTS["valor_proteinac_reactiva"]), format="%.4f")
        valor_transferrina = st.number_input("valor_transferrina", value=float(DEFAULTS["valor_transferrina"]))
        valor_vitamina_bdoce = st.number_input("valor_vitamina_bdoce", value=float(DEFAULTS["valor_vitamina_bdoce"]))

    with o3:
        valor_vitamina_d = st.number_input("valor_vitamina_d", value=float(DEFAULTS["valor_vitamina_d"]))
        medida_cintura = st.number_input("medida_cintura", value=float(DEFAULTS["medida_cintura"]))
        segundamedicion_cintura = st.number_input("segundamedicion_cintura", value=float(DEFAULTS["segundamedicion_cintura"]))

    st.markdown("### Segundas mediciones / antropometría")
    a1, a2, a3, a4 = st.columns(4)

    with a1:
        segundamedicion_peso = st.number_input("segundamedicion_peso", value=float(DEFAULTS["segundamedicion_peso"]))
    with a2:
        segundamedicion_estatura = st.number_input("segundamedicion_estatura", value=float(DEFAULTS["segundamedicion_estatura"]))
    with a3:
        distancia_rodilla_talon = st.number_input("distancia_rodilla_talon", value=float(DEFAULTS["distancia_rodilla_talon"]))
    with a4:
        circunferencia_de_la_pantorrilla = st.number_input("circunferencia_de_la_pantorrilla", value=float(DEFAULTS["circunferencia_de_la_pantorrilla"]))

    submit = st.form_submit_button("Predecir")

# ── Predicción ───────────────────────────────────────────────────────────────

if submit:
    if not api_key:
        st.error("Falta la API key (Bearer).")
        st.stop()

    row = {
        "sexo": sexo,
        "edad": edad,
        "concentracion_hemoglobina": concentracion_hemoglobina,
        "temperatura_ambiente": temperatura_ambiente,
        "valor_acido_urico": valor_acido_urico,
        "valor_albumina": valor_albumina,
        "valor_colesterol_hdl": valor_colesterol_hdl,
        "valor_colesterol_ldl": valor_colesterol_ldl,
        "valor_colesterol_total": valor_colesterol_total,
        "valor_creatina": valor_creatina,
        "resultado_glucosa": resultado_glucosa,
        "valor_insulina": valor_insulina,
        "valor_trigliceridos": valor_trigliceridos,
        "resultado_glucosa_promedio": resultado_glucosa_promedio,
        "valor_hemoglobina_glucosilada": valor_hemoglobina_glucosilada,
        "valor_ferritina": valor_ferritina,
        "valor_folato": valor_folato,
        "valor_homocisteina": valor_homocisteina,
        "valor_proteinac_reactiva": valor_proteinac_reactiva,
        "valor_transferrina": valor_transferrina,
        "valor_vitamina_bdoce": valor_vitamina_bdoce,
        "valor_vitamina_d": valor_vitamina_d,
        "peso": peso,
        "estatura": estatura,
        "medida_cintura": medida_cintura,
        "segundamedicion_peso": segundamedicion_peso,
        "segundamedicion_estatura": segundamedicion_estatura,
        "distancia_rodilla_talon": distancia_rodilla_talon,
        "circunferencia_de_la_pantorrilla": circunferencia_de_la_pantorrilla,
        "segundamedicion_cintura": segundamedicion_cintura,
        "tension_arterial": tension_arterial,
        "sueno_horas": sueno_horas,
        "masa_corporal": masa_corporal,
        "actividad_total": actividad_total,
    }

    with st.spinner("Consultando endpoint..."):
        try:
            resp_json = call_endpoint(url, api_key, row, int(timeout))
            _, label, prob = extract_aml_output(resp_json)

            st.subheader("Resultado")

            if prob is not None:
                st.metric("Probabilidad (Scored Probabilities)", f"{prob * 100:.2f}%")
            else:
                st.warning("No se encontró 'Scored Probabilities' en la respuesta.")

            if label is not None:
                st.write("Scored Labels:", label)
                st.write("Predicción:", "Hipertensión" if str(label) == "1.0" else "No hipertensión")

        except Exception as e:
            st.error(f"Error al consultar el endpoint: {e}")
