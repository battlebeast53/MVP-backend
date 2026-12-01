import os
from typing import List
from neo4j import GraphDatabase
from app.models.adaptive_schemas import TopicNode
from app.services.supabase_client import get_supabase_client    

class GraphService:
    def __init__(self):
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        user = os.getenv("NEO4J_USERNAME", "neo4j")
        password = os.getenv("NEO4J_PASSWORD", "password")
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def seed_graph(self):
        query = """
        // Math
        MERGE (m:Subject {name: 'Math'})
        MERGE (t1:Topic {name: 'Arithmetic', subject: 'Math', difficulty_level: 'easy'})
        MERGE (t2:Topic {name: 'Algebra', subject: 'Math', difficulty_level: 'medium'})
        MERGE (t3:Topic {name: 'Linear Equations', subject: 'Math', difficulty_level: 'medium'})
        MERGE (t4:Topic {name: 'Quadratic Equations', subject: 'Math', difficulty_level: 'hard'})
        MERGE (t5:Topic {name: 'Calculus', subject: 'Math', difficulty_level: 'very_hard'})
        MERGE (t1)-[:BELONGS_TO]->(m)
        MERGE (t2)-[:BELONGS_TO]->(m)
        MERGE (t3)-[:BELONGS_TO]->(m)
        MERGE (t4)-[:BELONGS_TO]->(m)
        MERGE (t5)-[:BELONGS_TO]->(m)
        MERGE (t2)-[:REQUIRES]->(t1)
        MERGE (t3)-[:REQUIRES]->(t2)
        MERGE (t4)-[:REQUIRES]->(t3)
        MERGE (t5)-[:REQUIRES]->(t4)
        
        // Physics
        MERGE (p:Subject {name: 'Physics'})
        MERGE (p1:Topic {name: 'Units', subject: 'Physics', difficulty_level: 'easy'})
        MERGE (p2:Topic {name: 'Kinematics', subject: 'Physics', difficulty_level: 'medium'})
        MERGE (p3:Topic {name: 'Newton\\'s Laws', subject: 'Physics', difficulty_level: 'medium'})
        MERGE (p4:Topic {name: 'Work & Energy', subject: 'Physics', difficulty_level: 'hard'})
        MERGE (p5:Topic {name: 'Momentum', subject: 'Physics', difficulty_level: 'hard'})
        MERGE (p1)-[:BELONGS_TO]->(p)
        MERGE (p2)-[:BELONGS_TO]->(p)
        MERGE (p3)-[:BELONGS_TO]->(p)
        MERGE (p4)-[:BELONGS_TO]->(p)
        MERGE (p5)-[:BELONGS_TO]->(p)
        MERGE (p2)-[:REQUIRES]->(p1)
        MERGE (p3)-[:REQUIRES]->(p2)
        MERGE (p4)-[:REQUIRES]->(p3)
        MERGE (p5)-[:REQUIRES]->(p4)

        // CS
        MERGE (cs:Subject {name: 'CS'})
        MERGE (c1:Topic {name: 'Variables', subject: 'CS', difficulty_level: 'easy'})
        MERGE (c2:Topic {name: 'Loops', subject: 'CS', difficulty_level: 'easy'})
        MERGE (c3:Topic {name: 'Functions', subject: 'CS', difficulty_level: 'medium'})
        MERGE (c4:Topic {name: 'Arrays', subject: 'CS', difficulty_level: 'medium'})
        MERGE (c5:Topic {name: 'Recursion', subject: 'CS', difficulty_level: 'hard'})
        MERGE (c6:Topic {name: 'Sorting Algorithms', subject: 'CS', difficulty_level: 'hard'})
        MERGE (c1)-[:BELONGS_TO]->(cs)
        MERGE (c2)-[:BELONGS_TO]->(cs)
        MERGE (c3)-[:BELONGS_TO]->(cs)
        MERGE (c4)-[:BELONGS_TO]->(cs)
        MERGE (c5)-[:BELONGS_TO]->(cs)
        MERGE (c6)-[:BELONGS_TO]->(cs)
        MERGE (c2)-[:REQUIRES]->(c1)
        MERGE (c3)-[:REQUIRES]->(c2)
        MERGE (c4)-[:REQUIRES]->(c3)
        MERGE (c5)-[:REQUIRES]->(c4)
        MERGE (c6)-[:REQUIRES]->(c4)
        """
        with self.driver.session() as session:
            session.run(query)

    def _get_student_topics_theta(self, student_id: str, subject: str) -> dict:
        supabase = get_supabase_client()
        res = supabase.table("theta_scores").select("topic, theta").eq("student_id", student_id).eq("subject", subject).execute()
        return {row["topic"]: row["theta"] for row in res.data} if res.data else {}

    def _annotate_status(self, topics: List[TopicNode], thetas: dict) -> List[TopicNode]:
        for t in topics:
            theta = thetas.get(t.name)
            if theta is None:
                t.status = "not_started"
            elif theta < -0.5:
                t.status = "gap"
            elif theta > 1.0:
                t.status = "strong"
            else:
                t.status = "weak"
        return topics

    def get_prerequisites(self, topic: str, subject: str) -> List[TopicNode]:
        query = """
        MATCH (t:Topic {name: $topic, subject: $subject})-[:REQUIRES]->(pre:Topic)
        RETURN pre.name AS name, pre.subject AS subject, pre.difficulty_level AS difficulty_level
        """
        with self.driver.session() as session:
            result = session.run(query, topic=topic, subject=subject)
            return [TopicNode(name=r["name"], subject=r["subject"], difficulty_level=r["difficulty_level"]) for r in result]

    def get_next_topics(self, topic: str, subject: str, student_id: str) -> List[TopicNode]:
        query = """
        MATCH (t:Topic {name: $topic, subject: $subject})<-[:REQUIRES]-(next:Topic)
        RETURN next.name AS name, next.subject AS subject, next.difficulty_level AS difficulty_level
        LIMIT 3
        """
        thetas = self._get_student_topics_theta(student_id, subject)
        with self.driver.session() as session:
            result = session.run(query, topic=topic, subject=subject)
            topics = [TopicNode(name=r["name"], subject=r["subject"], difficulty_level=r["difficulty_level"]) for r in result]
            return self._annotate_status(topics, thetas)

    def find_knowledge_gaps(self, student_id: str, subject: str) -> List[TopicNode]:
        thetas = self._get_student_topics_theta(student_id, subject)
        gap_topics = [topic for topic, theta in thetas.items() if theta < -0.5]
        if not gap_topics:
            return []

        query = """
        MATCH (t:Topic) WHERE t.name IN $topics AND t.subject = $subject
        RETURN t.name AS name, t.subject AS subject, t.difficulty_level AS difficulty_level
        """
        with self.driver.session() as session:
            result = session.run(query, topics=gap_topics, subject=subject)
            return [TopicNode(name=r["name"], subject=r["subject"],
                            difficulty_level=r["difficulty_level"], status="gap") for r in result]

    def get_learning_path(self, student_id: str, subject: str, target_topic: str) -> List[TopicNode]:
    # REQUIRES goes: harder -[:REQUIRES]-> easier
    # So path from root to target = reverse of REQUIRES chain
        query = """
        MATCH path = shortestPath(
            (target:Topic {name: $target, subject: $subject})-[:REQUIRES*]->(root:Topic {subject: $subject})
        )
        WHERE NOT (root)-[:REQUIRES]->()
        RETURN nodes(path) AS path_nodes
        """
        with self.driver.session() as session:
            result = session.run(query, target=target_topic, subject=subject)
            record = result.single()
            if not record:
                return []
            nodes_data = record["path_nodes"]
            nodes_data.reverse()  # study order: root → target
            topics = [TopicNode(name=n["name"], subject=n["subject"],
                                difficulty_level=n["difficulty_level"]) for n in nodes_data]
            thetas = self._get_student_topics_theta(student_id, subject)
            return self._annotate_status(topics, thetas)