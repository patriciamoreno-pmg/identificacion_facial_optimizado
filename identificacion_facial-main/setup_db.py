
import psycopg2
from psycopg2 import sql

# Configuración de conexión
DB_CONFIG = {
    "host": "localhost",
    "user": "postgres",
    "password": "patricia_Moreno",
    "port": "5432"
}
DB_NAME = "reconocimiento_facial"

def setup_postgres():
    try:
        # 1. Conectar al servidor por defecto para crear la DB si no existe
        conn = psycopg2.connect(dbname="postgres", **DB_CONFIG)
        conn.autocommit = True
        cur = conn.cursor()
        
        # Verificar si la base de datos existe
        cur.execute(f"SELECT 1 FROM pg_catalog.pg_database WHERE datname = '{DB_NAME}'")
        exists = cur.fetchone()
        if not exists:
            print(f"Creando base de datos '{DB_NAME}'...")
            cur.execute(sql.CREATE_DATABASE(DB_NAME))
        else:
            print(f"La base de datos '{DB_NAME}' ya existe.")
        
        cur.close()
        conn.close()

        # 2. Conectar a la base de datos específica para crear la tabla
        conn = psycopg2.connect(dbname=DB_NAME, **DB_CONFIG)
        cur = conn.cursor()
        cur.execute('''
            CREATE TABLE IF NOT EXISTS historial (
                id SERIAL PRIMARY KEY,
                nombre VARCHAR(255) NOT NULL,
                fecha DATE NOT NULL,
                hora TIME NOT NULL,
                score FLOAT NOT NULL
            )
        ''')
        conn.commit()
        print("Tabla 'historial' verificada/creada exitosamente en PostgreSQL.")
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print(f"Error configurando PostgreSQL: {e}")
        return False

if __name__ == "__main__":
    setup_postgres()
