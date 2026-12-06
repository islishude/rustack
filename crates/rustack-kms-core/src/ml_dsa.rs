//! FIPS 204 signing and verification for the KMS ML-DSA key specs.

use std::sync::Arc;

use ml_dsa::{
    MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Seed, Signature, SigningKey, VerifyingKey,
    pkcs8::{DecodePublicKey, EncodePublicKey},
};
use rand::{TryRng as _, rngs::SysRng};
use rustack_kms_model::{
    error::KmsError,
    types::{KeySpec, MessageType},
};
use zeroize::Zeroizing;

use crate::key::KeyMaterial;

const MAX_MESSAGE_LEN: usize = 4096;
const MU_LEN: usize = 64;
const MAX_SIGNATURE_LEN: usize = 6144;

enum Message<'a> {
    Raw(&'a [u8]),
    ExternalMu([u8; MU_LEN]),
}

impl<'a> Message<'a> {
    fn parse(bytes: &'a [u8], message_type: &MessageType) -> Result<Self, KmsError> {
        match message_type {
            MessageType::Raw if (1..=MAX_MESSAGE_LEN).contains(&bytes.len()) => {
                Ok(Self::Raw(bytes))
            }
            MessageType::Raw => Err(KmsError::validation(
                "ML-DSA RAW messages must contain 1 to 4096 bytes",
            )),
            MessageType::ExternalMu => bytes
                .try_into()
                .map(Self::ExternalMu)
                .map_err(|_| KmsError::validation("ML-DSA EXTERNAL_MU messages must be 64 bytes")),
            MessageType::Digest => Err(KmsError::validation(
                "ML-DSA requires MessageType RAW or EXTERNAL_MU",
            )),
        }
    }
}

pub(super) fn generate_key(spec: &KeySpec) -> Result<KeyMaterial, KmsError> {
    match spec {
        KeySpec::MlDsa44 => generate_key_pair::<MlDsa44>(),
        KeySpec::MlDsa65 => generate_key_pair::<MlDsa65>(),
        KeySpec::MlDsa87 => generate_key_pair::<MlDsa87>(),
        _ => Err(KmsError::internal_error("Invalid ML-DSA key spec")),
    }
}

fn generate_key_pair<P: MlDsaParams>() -> Result<KeyMaterial, KmsError>
where
    VerifyingKey<P>: EncodePublicKey,
{
    let mut seed = Arc::new(Zeroizing::new(Seed::default()));
    SysRng
        .try_fill_bytes(Arc::make_mut(&mut seed).as_mut_slice())
        .map_err(|_| KmsError::internal_error("Failed to generate an ML-DSA key"))?;
    let key = SigningKey::<P>::from_seed(&seed);
    let public_key_der = key
        .as_ref()
        .to_public_key_der()
        .map_err(|_| KmsError::internal_error("Failed to encode the ML-DSA public key"))?;
    Ok(KeyMaterial::MlDsa {
        seed,
        public_key_der: public_key_der.into_vec(),
    })
}

pub(super) fn sign(
    spec: &KeySpec,
    seed: &Seed,
    bytes: &[u8],
    message_type: &MessageType,
) -> Result<Vec<u8>, KmsError> {
    let message = Message::parse(bytes, message_type)?;
    match spec {
        KeySpec::MlDsa44 => sign_message::<MlDsa44>(seed, message),
        KeySpec::MlDsa65 => sign_message::<MlDsa65>(seed, message),
        KeySpec::MlDsa87 => sign_message::<MlDsa87>(seed, message),
        _ => Err(KmsError::internal_error("Invalid ML-DSA key spec")),
    }
}

fn sign_message<P: MlDsaParams>(seed: &Seed, message: Message<'_>) -> Result<Vec<u8>, KmsError> {
    let key = SigningKey::<P>::from_seed(seed);
    let expanded = key.expanded_key();
    let signature = match message {
        Message::Raw(bytes) => expanded.sign_randomized(bytes, &[], &mut SysRng),
        Message::ExternalMu(mu) => expanded.sign_mu_randomized(&mu.into(), &mut SysRng),
    }
    .map_err(|_| KmsError::internal_error("ML-DSA signing failed"))?;
    Ok(signature.encode().to_vec())
}

pub(super) fn verify(
    spec: &KeySpec,
    public_key_der: &[u8],
    bytes: &[u8],
    signature: &[u8],
    message_type: &MessageType,
) -> Result<bool, KmsError> {
    let message = Message::parse(bytes, message_type)?;
    if !(1..=MAX_SIGNATURE_LEN).contains(&signature.len()) {
        return Err(KmsError::validation(
            "Signature must contain 1 to 6144 bytes",
        ));
    }
    match spec {
        KeySpec::MlDsa44 => verify_message::<MlDsa44>(public_key_der, message, signature),
        KeySpec::MlDsa65 => verify_message::<MlDsa65>(public_key_der, message, signature),
        KeySpec::MlDsa87 => verify_message::<MlDsa87>(public_key_der, message, signature),
        _ => Err(KmsError::internal_error("Invalid ML-DSA key spec")),
    }
}

fn verify_message<P: MlDsaParams>(
    public_key_der: &[u8],
    message: Message<'_>,
    signature: &[u8],
) -> Result<bool, KmsError>
where
    VerifyingKey<P>: DecodePublicKey,
{
    let Ok(signature) = Signature::<P>::try_from(signature) else {
        return Ok(false);
    };
    let key = VerifyingKey::<P>::from_public_key_der(public_key_der)
        .map_err(|_| KmsError::internal_error("Failed to load the ML-DSA public key"))?;
    Ok(match message {
        Message::Raw(bytes) => key.verify_with_context(bytes, &[], &signature),
        Message::ExternalMu(mu) => key.verify_mu(&mu.into(), &signature),
    })
}

#[cfg(test)]
mod tests {
    use aws_lc_rs::signature::{ML_DSA_44, UnparsedPublicKey};
    use ml_dsa::signature::digest::Update as _;

    use super::*;

    #[test]
    fn test_should_verify_external_mu_signature_offline_with_the_original_message() {
        let spec = KeySpec::MlDsa44;
        let KeyMaterial::MlDsa {
            seed,
            public_key_der,
        } = generate_key(&spec).unwrap()
        else {
            panic!("expected ML-DSA key material");
        };
        let message = vec![42; MAX_MESSAGE_LEN + 1];
        let key = VerifyingKey::<MlDsa44>::from_public_key_der(&public_key_der).unwrap();
        let mu = key
            .compute_mu(
                |hasher| {
                    hasher.update(&message);
                    Ok(())
                },
                &[],
            )
            .unwrap();
        let signature = sign(&spec, &seed, mu.as_slice(), &MessageType::ExternalMu).unwrap();

        let offline_key = UnparsedPublicKey::new(&ML_DSA_44, &public_key_der);
        assert!(offline_key.verify(&message, &signature).is_ok());
    }

    #[test]
    fn test_should_redact_ml_dsa_key_material() {
        let material = generate_key(&KeySpec::MlDsa44).unwrap();
        assert_eq!(format!("{material:?}"), "MlDsa(<REDACTED>)");
    }
}
