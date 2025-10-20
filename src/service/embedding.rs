use crate::plugins::fastembed::{ImgEmbedding, TxtEmbedding};
use anyhow::Context;
use serde::Deserialize;
use spring::plugin::service::Service;

#[derive(Clone, Service)]
pub struct EmbeddingServiceImpl {
    #[inject(component)]
    text_embedding: TxtEmbedding,
    #[inject(component)]
    image_embedding: ImgEmbedding,
}

/// 距离度量类型
#[derive(Debug, Clone, Copy, Deserialize)]
pub enum DistanceMetric {
    /// 欧几里得距离 (L2)
    Euclidean,
    /// 余弦距离 = 1 - 余弦相似度
    Cosine,
}

impl EmbeddingServiceImpl {
    pub async fn text_embedding(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        let mut embeddings = self
            .text_embedding
            .embed(vec![text], None)
            .context("txt embedding failed")?;
        let embedding = embeddings.remove(0);
        Ok(embedding)
    }

    pub async fn batch_text_embedding(&self, texts: Vec<String>) -> anyhow::Result<Vec<Vec<f32>>> {
        let embeddings = self
            .text_embedding
            .embed(texts, None)
            .context("txt embedding failed")?;
        Ok(embeddings)
    }

    pub async fn text_similarity(
        &self,
        text1: &str,
        text2: &str,
        algo: DistanceMetric,
    ) -> anyhow::Result<f32> {
        let mut embeddings = self
            .text_embedding
            .embed(vec![text1, text2], None)
            .context("txt embedding failed")?;
        let embedding2 = embeddings.remove(1);
        let embedding1 = embeddings.remove(0);

        let a = ndarray::Array1::from_vec(embedding1);
        let b = ndarray::Array1::from_vec(embedding2);

        Ok(match algo {
            DistanceMetric::Euclidean => {
                // √Σ(xᵢ − yᵢ)²
                (&a - &b).mapv(|x| x * x).sum().sqrt()
            }
            DistanceMetric::Cosine => {
                // 1 - (x·y / (‖x‖‖y‖))
                let dot = a.dot(&b);
                let norm = (a.dot(&a) * b.dot(&b)).sqrt();
                1.0 - dot / norm
            }
        })
    }

    pub async fn img_embedding(&self, img: &[u8]) -> anyhow::Result<Vec<f32>> {
        let mut embeddings = self
            .image_embedding
            .embed_bytes(&[img], None)
            .context("img embedding failed")?;
        let embedding = embeddings.remove(0);
        Ok(embedding)
    }
}
