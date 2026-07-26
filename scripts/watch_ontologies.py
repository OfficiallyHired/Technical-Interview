import glob
import time
from collections import defaultdict
from neo4j import GraphDatabase
import yaml
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

# Neo4j Connection Settings
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "clansclans"  # <--- Update your password here


def sync_yaml_to_neo4j():
    print("Change detected! Syncing YAML files to Neo4j...")
    driver = GraphDatabase.driver(
        NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
    )

    yaml_files = ["src/knowledge/data/ontology.core.yaml", "src/knowledge/data/ontology.mldl.yaml"] # glob.glob("**/*.yaml", recursive=True)
    print(f"Found {len(yaml_files)} YAML files: {yaml_files}")
    
    if not yaml_files:
        print("WARNING: No YAML files were found! Check your paths.")
        return    
    nodes = []
    edges_by_type = defaultdict(list)

    for file_path in yaml_files:
        with open(file_path, "r") as f:
            data = yaml.safe_load(f)
            
            # Parse Nodes
            if "nodes" in data:
                nodes.extend(data["nodes"])
                
            # Parse Edges and group them by relationship type
            if "edges" in data:
                for edge in data["edges"]:
                    rel_type = edge["kind"].upper()
                    edges_by_type[rel_type].append(edge)

    with driver.session() as session:
        # Clear existing data
        session.run("MATCH (n) DETACH DELETE n;")

        # 1. Create Nodes
        if nodes:
            session.run(
                """
                UNWIND $nodes AS item
                MERGE (n:Topic {id: item.id})
                SET n.name = item.label,
                    n.category = item.category,
                    n.definition = item.definition;
                """,
                nodes=nodes,
            )

        # --- NEW ADDITION: Turn categories into Labels for styling ---
        categories = set(item.get("category") for item in nodes if "category" in item)
        for cat in categories:
            # Capitalize the category name (e.g., 'domain' -> 'Domain')
            label = cat.title().replace("_", "") 
            session.run(f"MATCH (n:Topic {{category: $cat}}) SET n:{label}", cat=cat)# type:ignore

        # 2. Create Relationships without APOC
        for rel_type, rel_list in edges_by_type.items():
            query = f"""
            UNWIND $rels AS rel
            MATCH (a:Topic {{id: rel.from}}), (b:Topic {{id: rel.to}})
            MERGE (a)-[:{rel_type}]->(b)
            """
            session.run(query, rels=rel_list)# type:ignore

    driver.close()
    print("Sync complete! Refresh your query in Neo4j Browser.")


class YAMLHandler(FileSystemEventHandler):

    def on_modified(self, event):
        if event.src_path.endswith(".yaml"): # type:ignore
            sync_yaml_to_neo4j()


if __name__ == "__main__":
    # Run once at startup
    sync_yaml_to_neo4j()

    # Watch directory for changes
    event_handler = YAMLHandler()
    observer = Observer()
    observer.schedule(event_handler, path=".", recursive=False)
    observer.start()
    print("Watching for YAML changes... (Press Ctrl+C to stop)")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()